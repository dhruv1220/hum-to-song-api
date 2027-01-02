"""Monophonic pitch extraction for hummed audio.

YIN (de Cheveigne & Kawahara) implemented with numpy FFT autocorrelation —
no heavy ML dependency. For a single hummed/sung/whistled line this is the
right v1 tool; Basic Pitch / CREPE are the comparison point later (they win
on polyphony and noisy recordings, at the cost of a model runtime).

Pipeline: WAV -> frames -> YIN f0 + voicing -> median smoothing ->
note segmentation (quantized semitones, short-segment pruning).
"""

from __future__ import annotations

import wave
from dataclasses import dataclass

import numpy as np

FMIN, FMAX = 65.0, 1200.0  # hum/sing range (default track)
# Whistling sits well above singing (fundamentals commonly
# 1-3 kHz), but widening the default track to cover it lets
# broadband noise back in: measured 2027-01-02, a single
# 65-3000 Hz track took white-noise SNR 0 dB proxy hums from
# 48/60 top-1 to 0/60 (all frames unvoiced), while the narrow
# track folds whistled notes above 1200 Hz down an octave
# inconsistently (whistle proxy +19 semitones: 31/60 top-1,
# +24: 13/60). So the wide range is a second hypothesis track
# (extract_hypotheses), fused by matcher confidence only when
# it actually hears high fundamentals -- never a replacement
# for the narrow track.
WIDE_FMAX = 3000.0
WIDE_BAND_HI = (3200.0, 4000.0)  # band-limit raised-cosine edge


@dataclass
class Note:
    midi: int
    start: float  # seconds
    end: float
    cents_off: float = 0.0  # median deviation from the quantized note

    @property
    def duration(self) -> float:
        return self.end - self.start


def read_wav(source) -> tuple[np.ndarray, int]:
    """Read a WAV file (path or binary file object, e.g. an HTTP body
    wrapped in io.BytesIO) -> (mono float32 in [-1, 1], sample_rate)."""
    with wave.open(source, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported sample width {width}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return np.ascontiguousarray(x), sr


def write_wav(path: str, x: np.ndarray, sr: int) -> None:
    pcm = np.clip(x, -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _yin_f0(frame: np.ndarray, sr: int, fmax: float = FMAX) -> tuple[float, float]:
    """YIN on one frame -> (f0_hz or 0 if unvoiced, aperiodicity 0..1)."""
    n = len(frame)
    tau_min = max(2, int(sr / fmax))
    tau_max = min(n // 2, int(sr / FMIN))
    if tau_max <= tau_min:
        return 0.0, 1.0
    # Difference function via FFT autocorrelation:
    # d(tau) = r(0) + r_tau(0) - 2*r(tau); use the standard approximation
    # with the full-frame energy (adequate for voicing + period picking).
    fft = np.fft.rfft(frame, n=2 * n)
    acf = np.fft.irfft(fft * np.conj(fft))[: tau_max + 1]
    d = acf[0] + acf[0] - 2.0 * acf  # approx; d[0] = 0
    d = np.maximum(d, 0.0)
    # Cumulative mean normalized difference function.
    cmndf = np.ones_like(d)
    cumsum = np.cumsum(d[1:])
    taus = np.arange(1, len(d))
    cmndf[1:] = d[1:] * taus / np.maximum(cumsum, 1e-12)
    # First dip below threshold, else global min in range.
    threshold = 0.12
    tau = -1
    t = tau_min
    while t < tau_max:
        if cmndf[t] < threshold:
            while t + 1 <= tau_max and cmndf[t + 1] < cmndf[t]:
                t += 1
            tau = t
            break
        t += 1
    if tau < 0:
        tau = tau_min + int(np.argmin(cmndf[tau_min : tau_max + 1]))
    aperiodicity = float(cmndf[tau])
    # Parabolic interpolation for sub-sample period.
    if 0 < tau < len(cmndf) - 1:
        a, b, c = cmndf[tau - 1], cmndf[tau], cmndf[tau + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
        shift = float(np.clip(shift, -1.0, 1.0))
    else:
        shift = 0.0
    return sr / (tau + shift), aperiodicity


def normalize_level(x: np.ndarray) -> np.ndarray:
    """Remove DC and scale to a fixed robust peak (0.5).

    Recording level is not signal: phone hums arrive anywhere from
    clipping to -40 dBFS, and the frame RMS gate below is absolute,
    so an un-normalized quiet hum extracts zero notes (measured
    2027-01-01: proxy hums at gain 0.01, peak -46 dBFS, went
    57/60 -> 0/60 top-1; quiet + DC offset 57/60 unextractable).
    The peak is the 99.5th percentile of |x| so a click/pop cannot
    set the level, and gain is capped: near-digital-silence
    (robust peak < 1e-5) is returned DC-removed but unamplified,
    so silence and room tone stay below the RMS gate instead of
    being boosted into it. YIN's aperiodicity gate remains the
    voicing decision for amplified noise.
    """
    if len(x) == 0:
        return x
    x = x.astype(np.float64, copy=False)
    x = x - float(np.mean(x))
    peak = float(np.percentile(np.abs(x), 99.5))
    if peak < 1e-5:
        return x.astype(np.float32)
    gain = min(0.5 / peak, 1000.0)
    return (x * gain).astype(np.float32)


def band_limit(x: np.ndarray, sr: int,
               hi: tuple[float, float] = (1400.0, 1800.0)) -> np.ndarray:
    """Zero-phase FFT band-limit to the hum band (raised-cosine
    transitions 40-70 Hz and 1400-1800 Hz).

    YIN tracks the fundamental (FMIN-FMAX = 65-1200 Hz); energy
    outside that band is room noise, handling rumble, and hiss,
    and it destroys the aperiodicity voicing gate long before it
    masks the melody. Measured 2027-01-01 (two 60-hum proxy sets,
    seed DB): white noise SNR 5 dB top-1 22/60 and 17/60 raw ->
    52/60 and 53/60 band-limited; SNR 0 dB 0/60 (all frames
    rejected as unvoiced) -> 43/60 and 48/60; pink noise SNR 0
    0/60 -> 20/60; clean identical; noise-only still extracts
    zero notes. Reflection padding keeps the circular FFT from
    wrapping the clip's end into its start.
    """
    n = len(x)
    if n < 64:
        return x
    pad = min(n, sr // 2)
    xp = np.pad(x.astype(np.float64), pad, mode="reflect")
    spectrum = np.fft.rfft(xp)
    freqs = np.fft.rfftfreq(len(xp), 1.0 / sr)
    gain = np.ones_like(freqs)
    lo = (freqs - 40.0) / 30.0            # 0 at 40 Hz, 1 at 70 Hz
    hi_ramp = (hi[1] - freqs) / (hi[1] - hi[0])  # 1 at hi[0], 0 at hi[1]
    for ramp in (lo, hi_ramp):
        t = np.clip(ramp, 0.0, 1.0)
        gain *= 0.5 - 0.5 * np.cos(np.pi * t)
    y = np.fft.irfft(spectrum * gain, len(xp))
    return np.ascontiguousarray(y[pad:pad + n], dtype=np.float32)


def track_f0(x: np.ndarray, sr: int, hop_ms: float = 10.0,
             aper_max: float = 0.22, fmax: float = FMAX,
             band_hi: tuple[float, float] = (1400.0, 1800.0),
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (times_s, f0_hz [0=unvoiced], rms) per frame.

    Input is level-normalized and band-limited first (see
    normalize_level / band_limit), so the RMS gate is relative to
    the recording's own peak, not to full scale, and out-of-band
    noise cannot veto voicing."""
    x = band_limit(normalize_level(x), sr, hi=band_hi)
    frame_len = int(sr * 0.064)  # 64 ms window: >= 4 periods at 65 Hz
    hop = max(1, int(sr * hop_ms / 1000.0))
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    starts = np.arange(0, len(x) - frame_len + 1, hop)
    times = starts / sr
    f0 = np.zeros(len(starts))
    rms = np.zeros(len(starts))
    window = np.hanning(frame_len).astype(np.float32)
    for i, s in enumerate(starts):
        frame = x[s : s + frame_len]
        rms[i] = float(np.sqrt(np.mean(frame**2)))
        if rms[i] < 0.01:
            continue
        f, aper = _yin_f0(frame * window, sr, fmax=fmax)
        if aper < aper_max and FMIN <= f <= fmax:
            f0[i] = f
    return times, f0, rms


def _median_filter(v: np.ndarray, k: int = 5) -> np.ndarray:
    if len(v) < k:
        return v.copy()
    pad = k // 2
    vp = np.pad(v, pad, mode="edge")
    return np.array([np.median(vp[i : i + k]) for i in range(len(v))])


def segment_notes(
    times: np.ndarray, f0: np.ndarray, min_note_s: float = 0.05, max_gap_s: float = 0.09,
    median_k: int = 5, flutter_s: float = 0.06, hysteresis: float = 0.20
) -> list[Note]:
    """Quantize an f0 track into notes.

    Voiced frames -> MIDI float -> median smoothing (voiced only) ->
    run-length segments of rounded semitone -> drop segments shorter than
    min_note_s (absorbing them into neighbours) -> merge same-pitch
    segments separated by a short unvoiced gap.
    """
    # min_note_s 0.07 -> 0.05 on 2026-12-18: fresh 150-case proxy set
    # (seed 20261218), extraction interval-similarity vs performed
    # ground truth 0.795 -> 0.801 and matcher top-1/top-5
    # 44.7/53.3% -> 45.3/54.0%; 0.03-0.05 plateau, 0.10+ destroys
    # fast melody notes (sim 0.70). Short notes are real melody, not
    # segmentation artifacts -- dropping extracted notes <0.10s in
    # the matcher likewise costs top-1 39.2% -> 30.8% on the cached
    # 500 (results/query-clean-2026-12-18.md).
    hop = float(times[1] - times[0]) if len(times) > 1 else 0.01
    voiced = f0 > 0
    if not voiced.any():
        return []
    midi_f = np.where(voiced, 69.0 + 12.0 * np.log2(np.maximum(f0, 1e-6) / 440.0), np.nan)
    # Median-smooth within voiced runs (kills single-frame octave spikes).
    smooth = midi_f.copy()
    idx = np.flatnonzero(voiced)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    for run in runs:
        if len(run) >= 3:
            smooth[run] = _median_filter(midi_f[run], median_k)
    if hysteresis > 0:
        # Sticky semitone boundaries: drift near a boundary oscillates
        # the rounded pitch (over-segmentation: extracted/performed
        # note-count ratio 1.36-1.43 on bad/offkey proxy hums). Only
        # leave the current semitone once the smoothed pitch is
        # hysteresis beyond the boundary; large jumps switch
        # immediately. State resets on unvoiced frames.
        # hysteresis 0 -> 0.20 on 2026-12-23: two fresh vocal-line
        # proxy sets (seeds 20261223/20261224, n=300, 12.7k catalog)
        # candidate-restricted top-1/top-5 181/210 -> 196/229
        # (performed-notes ceiling 200/230), end-to-end identify()
        # 171/198 -> 186/206, note-count ratio 1.23-1.33 -> ~1.00.
        # The de-flutter window alone could not do this (flutter
        # 0.08-0.10 flat on the validation set; 0.12 eats real notes):
        # the fix is boundary stickiness, not a longer time window.
        # Median-k, min-note, cents-estimator and voicing-threshold
        # variants were all flat (results/extraction-hysteresis-
        # 2026-12-23.md).
        quant = np.full(len(smooth), -1, dtype=int)
        state: int | None = None
        for i in range(len(smooth)):
            if not voiced[i]:
                state = None
                continue
            cand = int(round(smooth[i]))
            if state is None or cand == state or abs(smooth[i] - state) > 0.5 + hysteresis:
                state = cand
            quant[i] = state
    else:
        quant = np.where(voiced, np.round(smooth), -1).astype(int)

    # Run-length encode (pitch, start_idx, end_idx_exclusive); -1 = unvoiced.
    segs: list[list] = []
    start = 0
    for i in range(1, len(quant) + 1):
        if i == len(quant) or quant[i] != quant[start]:
            segs.append([int(quant[start]), start, i])
            start = i
    # De-flutter: pitch drift near a semitone boundary makes the quantized
    # pitch oscillate (A B A B...), fragmenting one sung note into many.
    # Absorb short segments flanked by the same pitch, and short segments
    # one semitone from a longer neighbour, until stable.
    # flutter_s 0.12 -> 0.06 on 2026-12-20: at 0.12 the absorption ate
    # real stepwise melody notes (extracted/performed note count 0.70);
    # 0.06 keeps 1.05 and candidate-restricted vocal-line top-1 rose
    # 48.7% -> 58.7% (fresh n=150; 0.03 and 0.09 both worse). Same
    # lesson as min_note_s: short segments are usually real notes.
    flutter_frames = max(2, int(round(flutter_s / hop)))
    changed = True
    while changed:
        changed = False
        for i, seg in enumerate(segs):
            if seg[0] < 0 or seg[2] - seg[1] >= flutter_frames:
                continue
            prev_p = segs[i - 1][0] if i > 0 else -1
            next_p = segs[i + 1][0] if i + 1 < len(segs) else -1
            if prev_p >= 0 and prev_p == next_p and prev_p != seg[0]:
                seg[0] = prev_p
                changed = True
            elif prev_p >= 0 and abs(prev_p - seg[0]) == 1 and (
                next_p < 0 or abs(next_p - seg[0]) != 1
                or segs[i - 1][2] - segs[i - 1][1] >= segs[i + 1][2] - segs[i + 1][1]
            ):
                seg[0] = prev_p
                changed = True
            elif next_p >= 0 and abs(next_p - seg[0]) == 1:
                seg[0] = next_p
                changed = True
        # Re-merge neighbours that now share a pitch.
        compact: list[list] = []
        for seg in segs:
            if compact and compact[-1][0] == seg[0] and compact[-1][2] == seg[1]:
                compact[-1][2] = seg[2]
            else:
                compact.append(list(seg))
        segs = compact
    # Drop too-short voiced segments (relabel unvoiced), then re-merge.
    min_frames = max(1, int(round(min_note_s / hop)))
    for seg in segs:
        if seg[0] >= 0 and seg[2] - seg[1] < min_frames:
            seg[0] = -1
    merged: list[list] = []
    for seg in segs:
        if merged and merged[-1][0] == seg[0] and merged[-1][2] == seg[1]:
            merged[-1][2] = seg[2]
        else:
            merged.append(list(seg))
    # Merge same pitch across a short unvoiced gap (breath/consonant dips).
    gap_frames = int(round(max_gap_s / hop))
    out: list[list] = []
    i = 0
    while i < len(merged):
        if (
            i + 2 < len(merged)
            and merged[i][0] >= 0
            and merged[i + 1][0] == -1
            and merged[i + 1][2] - merged[i + 1][1] <= gap_frames
            and merged[i + 2][0] == merged[i][0]
        ):
            merged[i][2] = merged[i + 2][2]
            out.append(merged[i])
            i += 3
        else:
            out.append(merged[i])
            i += 1
    notes: list[Note] = []
    for pitch, s, e in out:
        if pitch < 0:
            continue
        seg_midi = smooth[s:e]
        seg_midi = seg_midi[~np.isnan(seg_midi)]
        cents = float(np.median(seg_midi - pitch) * 100.0) if len(seg_midi) else 0.0
        notes.append(
            Note(midi=pitch, start=float(times[s]), end=float(times[e - 1] + hop), cents_off=cents)
        )
    return notes


def extract_notes(x: np.ndarray, sr: int, wide: bool = False,
                  **segment_kw) -> list[Note]:
    """Notes from the narrow (singing) track, or with wide=True
    the whistle-range track (f0 to WIDE_FMAX)."""
    if wide:
        times, f0, _ = track_f0(x, sr, fmax=WIDE_FMAX, band_hi=WIDE_BAND_HI)
    else:
        times, f0, _ = track_f0(x, sr)
    return segment_notes(times, f0, **segment_kw)


# Coarse second segmentation of the same f0 track (2026-12-27): stickier
# semitone boundaries, longer de-flutter, longer minimum note, wider
# median. Alone it is worse (it eats fast melody: good-hum top-1 falls),
# but on drift-y bad hums it recovers songs the default segmentation
# loses -- oracle-any top-1 206 vs 196, top-5 235 vs 224 on the
# session-15 proxy sets (n=297). Matcher.identify_ensemble fuses the
# two only when the default reading is unconfident, so the coarse
# reading never overrides a confident default one
# (results/ensemble-2026-12-27.md).
COARSE_SEGMENTATION = dict(hysteresis=0.35, flutter_s=0.10,
                           min_note_s=0.09, median_k=7)


def extract_hypotheses(
        x: np.ndarray, sr: int,
) -> tuple[list[Note], list[Note], list[Note]]:
    """(default, coarse, wide) note hypotheses for one hum.

    Default and coarse are two segmentations of the narrow
    singing-range track; wide is the whistle-range track
    (2027-01-02, see WIDE_FMAX). Matcher.identify_ensemble
    decides which hypotheses to consult: coarse only when the
    default reading is unconfident, wide only when it hears
    fundamentals above the narrow range."""
    times, f0, _ = track_f0(x, sr)
    wide_times, wide_f0, _ = track_f0(x, sr, fmax=WIDE_FMAX,
                                      band_hi=WIDE_BAND_HI)
    return (segment_notes(times, f0),
            segment_notes(times, f0, **COARSE_SEGMENTATION),
            segment_notes(wide_times, wide_f0))


def extract_notes_from_wav(path: str) -> list[Note]:
    x, sr = read_wav(path)
    return extract_notes(x, sr)


def extract_notes_from_wav_bytes(data: bytes) -> list[Note]:
    """extract_notes_from_wav for an in-memory WAV (API request body)."""
    import io

    x, sr = read_wav(io.BytesIO(data))
    return extract_notes(x, sr)


# Phone recordings are m4a/aac, browsers send webm/opus, voice notes
# are ogg -- almost nobody hums into a WAV. WAV is parsed natively;
# anything else is decoded through ffmpeg when present (2026-12-26),
# so the API accepts what clients actually send. The decode is capped
# (first MAX_DECODE_S seconds, 16 kHz mono) and time-boxed: the input
# is untrusted, hums are 10-15 s, and a hostile or accidental hour-long
# upload must not pin a worker.
MAX_DECODE_S = 60
DECODE_TIMEOUT_S = 20
TARGET_SR = 16000


def _normalize_decoded(x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Cap duration and downsample to TARGET_SR.

    The ffmpeg path already returns first-60s 16 kHz mono; the
    native WAV path returned whatever arrived -- a 48 kHz stereo
    phone WAV cost ~4x the extraction time of the same hum at
    16 kHz (measured 2027-01-02: 0.45s vs 0.12s/clip, seed DB),
    and a 25 MB body could carry ~13 minutes of audio into a
    per-frame Python YIN loop plus a matcher DP linear in query
    length. Hums are 10-15s; nothing above 8 kHz carries the
    fundamental (wide track tops out at 3 kHz). FFT truncation
    is the anti-alias filter. Sample rates below TARGET_SR are
    kept as-is (8 kHz telephony hums extract fine).
    """
    x = x[: MAX_DECODE_S * sr]
    if sr <= TARGET_SR or len(x) == 0:
        return np.ascontiguousarray(x, dtype=np.float32), sr
    n_to = int(round(len(x) * TARGET_SR / sr))
    spectrum = np.fft.rfft(x.astype(np.float64))
    keep = n_to // 2 + 1
    y = np.fft.irfft(spectrum[:keep], n_to) * (n_to / len(x))
    return np.ascontiguousarray(y, dtype=np.float32), TARGET_SR


def decode_audio_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Audio bytes in any common container -> (mono float32, sr).

    WAV fast path (no subprocess); otherwise ffmpeg decode.
    Either way the result is mono, at most MAX_DECODE_S seconds,
    and at most TARGET_SR Hz. Raises ValueError with a
    client-actionable message when the bytes are not decodable audio
    or ffmpeg is unavailable.
    """
    import io
    import shutil
    import subprocess

    try:
        x, sr = read_wav(io.BytesIO(data))
        return _normalize_decoded(x, sr)
    except (wave.Error, EOFError, ValueError):
        pass
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError(
            "not a WAV file and ffmpeg is not installed to decode it; "
            "send WAV, or install ffmpeg for m4a/mp3/ogg/webm support")
    # Temp-file input, raw s16le output: mp4/m4a demuxing needs a
    # seekable input (moov atom at end of phone recordings breaks
    # pipe demux), and ffmpeg cannot seek a pipe to patch WAV header
    # sizes, so piped WAV would report 0 frames.
    import os
    import tempfile

    fd, tmp = tempfile.mkstemp(prefix="humto-decode-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", tmp,
             "-t", str(MAX_DECODE_S), "-ac", "1", "-ar", "16000",
             "-f", "s16le", "pipe:1"],
            capture_output=True, timeout=DECODE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise ValueError(
            f"audio decode timed out after {DECODE_TIMEOUT_S}s; "
            "send a 10-15s hum") from None
    finally:
        os.unlink(tmp)
    if proc.returncode != 0 or len(proc.stdout) < 2:
        raise ValueError(
            "could not decode audio (expected WAV, m4a, mp3, ogg, or "
            "webm of a 10-15s hum)")
    x = np.frombuffer(proc.stdout[:len(proc.stdout) // 2 * 2],
                      dtype=np.int16).astype(np.float32) / 32768.0
    return np.ascontiguousarray(x), 16000


def extract_notes_from_audio_bytes(data: bytes) -> list[Note]:
    """extract_notes for in-memory audio in any common container."""
    x, sr = decode_audio_bytes(data)
    return extract_notes(x, sr)


def extract_notes_from_audio(path: str) -> list[Note]:
    """extract_notes for an audio file in any common container."""
    with open(path, "rb") as f:
        return extract_notes_from_audio_bytes(f.read())


def extract_hypotheses_from_audio_bytes(
        data: bytes) -> tuple[list[Note], list[Note], list[Note]]:
    """extract_hypotheses for in-memory audio in any common container."""
    x, sr = decode_audio_bytes(data)
    return extract_hypotheses(x, sr)


def extract_hypotheses_from_audio(
        path: str) -> tuple[list[Note], list[Note], list[Note]]:
    """extract_hypotheses for an audio file in any common container."""
    with open(path, "rb") as f:
        return extract_hypotheses_from_audio_bytes(f.read())
