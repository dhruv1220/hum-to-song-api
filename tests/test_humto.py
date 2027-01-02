"""Unit tests: pitch extraction, matching, synth, MIDI roundtrip.

Run: python3 -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from humto.hook import find_hook
from humto.match import (GAP_COST, Matcher, OCTAVE_COST, REF_SKIP_COST,
                         _RefArrays, _align_cost_np, _align_costs_batched,
                         _collapse, _decode_gram, _features, _gram_codes,
                         _longest_tolerant_run, _pitch_cost, _pitch_lut,
                         _ref_features, _sub_cost, _sub_run_fracs,
                         _variant_grams, align_cost)
from humto.melodies import BY_ID, SEED_SONGS, parse_notes
from humto.midi import (MidiFile, MidiNote, extract_candidates,
                        extract_melody, parse_midi, read_midi, write_midi)
from humto.pitch import (MAX_DECODE_S, TARGET_SR, Note,
                         decode_audio_bytes, extract_hypotheses,
                         extract_notes)
from humto.synth import SR, synthesize_hum


def notes_from(midis, dur=0.45):
    return [Note(midi=m, start=i * dur, end=(i + 1) * dur) for i, m in enumerate(midis)]


class TestParseNotes(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_notes("C4:1 Eb4:0.5 R:2 F#5"),
                         [(60, 1.0), (63, 0.5), (None, 2.0), (78, 1.0)])


class TestPitch(unittest.TestCase):
    def test_pure_tone_440(self):
        t = np.arange(SR) / SR
        x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        notes = extract_notes(x, SR)
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0].midi, 69)

    def test_synth_good_hum_recovers_melody(self):
        rng = np.random.default_rng(7)
        song = BY_ID["ode-to-joy"]
        audio, meta = synthesize_hum(song, "good", rng)
        notes = extract_notes(audio, SR)
        self.assertGreaterEqual(len(notes), 10)
        matcher = Matcher(SEED_SONGS)
        top = matcher.identify(notes, top_k=5)
        self.assertEqual(top[0].song.id, "ode-to-joy")

    def test_silence_no_notes(self):
        self.assertEqual(extract_notes(np.zeros(SR, dtype=np.float32), SR), [])

    def test_quiet_and_dc_offset_hum_extracts_same_melody(self):
        # Recording level is not signal: a hum peaking at -46 dBFS
        # (gain 0.01) or sitting on a DC offset must extract the
        # same notes as the full-level original. Before level
        # normalization the absolute RMS gate returned zero notes.
        rng = np.random.default_rng(7)
        audio, _ = synthesize_hum(BY_ID["ode-to-joy"], "good", rng)
        base = [n.midi for n in extract_notes(audio, SR)]
        self.assertGreaterEqual(len(base), 10)
        for degraded in (audio * 0.01,
                         audio * 0.003,
                         np.clip(audio * 0.05 + 0.2, -1, 1),
                         np.clip(audio * 4, -1, 1)):
            notes = extract_notes(degraded.astype(np.float32), SR)
            self.assertEqual([n.midi for n in notes], base)

    def test_click_does_not_set_level(self):
        rng = np.random.default_rng(11)
        audio, _ = synthesize_hum(BY_ID["ode-to-joy"], "good", rng)
        base = [n.midi for n in extract_notes(audio, SR)]
        y = (audio * 0.01).copy()
        y[100], y[101] = 1.0, -1.0  # full-scale click before quiet hum
        notes = extract_notes(y.astype(np.float32), SR)
        self.assertEqual([n.midi for n in notes], base)

    def test_noisy_hum_still_extracts_melody(self):
        # Out-of-band noise must not veto voicing: at SNR 0 dB the
        # raw signal extracted zero notes (aperiodicity gate); the
        # band-limit in track_f0 recovers the melody.
        rng = np.random.default_rng(7)
        audio, _ = synthesize_hum(BY_ID["ode-to-joy"], "good", rng)
        noise = np.random.default_rng(1).standard_normal(len(audio))
        noise *= np.sqrt(np.mean(audio**2)) / np.sqrt(np.mean(noise**2))
        noisy = np.clip(audio + noise, -1, 1).astype(np.float32)  # SNR 0
        notes = extract_notes(noisy, SR)
        self.assertGreaterEqual(len(notes), 8)
        top = Matcher(SEED_SONGS).identify(notes, top_k=5)
        self.assertIn("ode-to-joy", [m.song.id for m in top])

    def test_quiet_noise_not_amplified_into_notes(self):
        rng = np.random.default_rng(3)
        for level in (0.01, 0.0001, 1e-6):
            x = (rng.standard_normal(SR * 5) * level).astype(np.float32)
            self.assertEqual(extract_notes(x, SR), [])

    def test_decode_caps_duration_and_sample_rate(self):
        # The ffmpeg path always returned first-60s 16 kHz mono;
        # native WAV returned whatever arrived, so a 48 kHz
        # stereo phone WAV cost ~4x extraction time and a long
        # upload could pin a worker in the per-frame YIN loop.
        import io
        import wave as wave_mod

        def wav_bytes(x, sr, channels=1):
            pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
            if channels == 2:
                pcm = np.repeat(pcm[:, None], 2, axis=1).ravel()
            buf = io.BytesIO()
            with wave_mod.open(buf, "wb") as w:
                w.setnchannels(channels)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(pcm.tobytes())
            return buf.getvalue()

        rng = np.random.default_rng(7)
        audio, _ = synthesize_hum(BY_ID["ode-to-joy"], "good", rng)
        base = [n.midi for n in extract_notes(audio, SR)]
        # 48 kHz stereo version of the same hum (FFT upsample).
        spectrum = np.fft.rfft(audio.astype(np.float64))
        n3 = len(audio) * 3
        padded = np.zeros(n3 // 2 + 1, dtype=complex)
        padded[:len(spectrum)] = spectrum
        audio48 = np.fft.irfft(padded, n3) * 3
        x, sr = decode_audio_bytes(wav_bytes(audio48, 48000, channels=2))
        self.assertEqual(sr, TARGET_SR)
        self.assertEqual([n.midi for n in extract_notes(x, sr)], base)
        # Over-long upload truncates to the decode cap.
        x, sr = decode_audio_bytes(
            wav_bytes(np.tile(audio48, 20), 48000, channels=2))
        self.assertLessEqual(len(x) / sr, MAX_DECODE_S)
        # Below-target sample rates are kept, not upsampled.
        x, sr = decode_audio_bytes(wav_bytes(audio[::2], 8000))
        self.assertEqual(sr, 8000)

    def test_short_stepwise_notes_survive_segmentation(self):
        # 90ms stepwise notes are real melody; the old 0.12s
        # de-flutter window absorbed them into neighbours
        # (2026-12-20: extracted/performed note count was 0.70).
        from humto.pitch import segment_notes
        midis = [60, 62, 64, 65, 64, 62, 60]
        frames_per_note = 9  # 10ms hop
        f0 = np.concatenate([
            np.full(frames_per_note, 440.0 * 2 ** ((m - 69) / 12))
            for m in midis])
        times = np.arange(len(f0)) * 0.01
        notes = segment_notes(times, f0)
        self.assertEqual([n.midi for n in notes], midis)

    def test_hysteresis_stops_boundary_oscillation(self):
        # A note sung ~50 cents sharp with vibrato straddles the
        # semitone boundary: plain rounding fragments it into many
        # notes (extracted/performed count 1.36-1.43 on bad/offkey
        # proxy hums, 2026-12-23); sticky boundaries keep it one note
        # while a real stepwise move still switches.
        from humto.pitch import segment_notes
        t = np.arange(200) * 0.01
        drift = 60.45 + 0.15 * np.sin(2 * np.pi * 5 * t[:100])
        step = np.full(50, 62.0)
        tail = np.full(50, 60.0)
        midi_f = np.concatenate([drift, step, tail])
        f0 = 440.0 * 2 ** ((midi_f - 69) / 12)
        plain = segment_notes(t, f0, hysteresis=0.0)
        sticky = segment_notes(t, f0, hysteresis=0.20)
        self.assertGreater(len(plain), 3)
        self.assertEqual([n.midi for n in sticky], [60, 62, 60])


class TestMatch(unittest.TestCase):
    def setUp(self):
        self.matcher = Matcher(SEED_SONGS)

    def test_exact_excerpt_top1(self):
        song = BY_ID["twinkle"]
        midis = [m for m, _ in song.notes[:12]]
        top = self.matcher.identify(notes_from(midis))
        self.assertEqual(top[0].song.id, "twinkle")
        self.assertGreater(top[0].confidence, 0.9)

    def test_confidence_is_calibrated_softmax(self):
        song = BY_ID["twinkle"]
        exact = self.matcher.identify(
            notes_from([m for m, _ in song.notes[:12]]), top_k=5)
        confs = [m.confidence for m in exact]
        self.assertTrue(all(0.0 <= c <= 1.0 for c in confs))
        self.assertEqual(confs, sorted(confs, reverse=True))
        self.assertLessEqual(sum(confs), 1.0 + 1e-9)
        # A scrambled query fits nothing well and has no clear
        # winner: top confidence must collapse vs the exact excerpt.
        scrambled = self.matcher.identify(
            notes_from([60, 71, 63, 78, 55, 69, 62, 74, 58, 66]),
            top_k=5)
        self.assertLess(scrambled[0].confidence, exact[0].confidence)

    def test_transposed_top1(self):
        song = BY_ID["fur-elise"]
        midis = [m - 7 for m, _ in song.notes[:14]]
        top = self.matcher.identify(notes_from(midis, dur=0.25))
        self.assertEqual(top[0].song.id, "fur-elise")

    def test_dropped_and_extra_notes_still_top1(self):
        song = BY_ID["happy-birthday"]
        midis = [m for m, _ in song.notes[:16]]
        mangled = midis[:4] + midis[5:9] + [midis[9] + 12] + midis[10:]  # drop + octave jump
        top = self.matcher.identify(notes_from(mangled))
        self.assertEqual(top[0].song.id, "happy-birthday")

    def test_offkey_shift_in_top5(self):
        song = BY_ID["jingle-bells"]
        midis = [m for m, _ in song.notes[:16]]
        shifted = midis[:8] + [m + 1 for m in midis[8:]]
        top = self.matcher.identify(notes_from(shifted))
        self.assertIn("jingle-bells", [m.song.id for m in top])

    def test_too_few_notes(self):
        self.assertEqual(self.matcher.identify(notes_from([60, 62])), [])

    def test_ref_skip_cheaper_than_query_drop(self):
        # Asymmetric gaps (2026-12-22): skipping reference intervals
        # costs REF_SKIP_COST each, dropping query intervals GAP_COST.
        # Query [2, 2] inside reference [2, 9, 9, 2]: two ref skips.
        self.assertAlmostEqual(
            align_cost([2, 2], [0, 0], [2, 9, 9, 2], [0] * 4),
            2 * REF_SKIP_COST)
        self.assertLess(REF_SKIP_COST, GAP_COST)

    def test_ref_features_matches_python_reference(self):
        rng = np.random.default_rng(20261222)
        for _ in range(200):
            n = int(rng.integers(0, 40))
            midis = rng.integers(50, 80, size=n).tolist()
            durs = rng.uniform(0.05, 2.0, size=n).tolist()
            notes = tuple(zip(midis, durs))
            r_int, r_rhy = _ref_features(notes)
            exp_int, exp_rhy = _features(*_collapse(midis, durs))
            self.assertEqual(r_int.tolist(), exp_int)
            np.testing.assert_allclose(r_rhy, exp_rhy, rtol=0, atol=1e-12)

    def test_gram_codes_match_ngrams(self):
        rng = np.random.default_rng(20261222)
        for _ in range(200):
            n = int(rng.integers(0, 40))
            intervals = rng.integers(-15, 16, size=n)
            decoded = {_decode_gram(int(c))
                       for c in _gram_codes(intervals.astype(np.int64))}
            self.assertEqual(decoded, Matcher._ngrams(intervals.tolist()))

    def test_align_cost_exact_is_zero(self):
        self.assertEqual(align_cost([2, 2, -1], [0, 0, 0], [5, 2, 2, -1, 3], [0] * 5), 0.0)

    def test_pitch_cost_exact_at_integers(self):
        # Continuous cost must reproduce the tuned discrete table at
        # integer deviations, so in-tune queries score as before.
        for ad, expected in [(0, 0.0), (1, 0.3), (2, 0.9), (3, 1.7),
                             (4, 1.8), (6, 2.0)]:
            self.assertAlmostEqual(_pitch_cost(ad), expected, places=9)

    def test_pitch_lut_matches_sub_cost(self):
        # The DP's lookup table must reproduce _sub_cost's pitch part
        # exactly for every integer reference interval, including
        # octave-displaced and contour-flip cases (rhythm zeroed).
        for qi in (0.0, 0.4, 2.4, -3.7, 7.0, 14.0, -12.3):
            lut = _pitch_lut(qi, -30, 30)
            for r in range(-30, 31):
                self.assertEqual(lut[r + 30], _sub_cost(qi, r, 0.0, 0.0))

    def test_fractional_interval_cheaper_than_quantized_error(self):
        # A sharp note makes a 2.4 interval where the song has 2:
        # cheaper than the quantized reading (3 vs 2, a full semitone
        # error) and cheaper than a genuinely wrong interval.
        near = align_cost([2.4, 2.4], [0, 0], [2, 2], [0, 0])
        quantized = align_cost([3, 3], [0, 0], [2, 2], [0, 0])
        wrong = align_cost([4.4, 4.4], [0, 0], [2, 2], [0, 0])
        self.assertLess(near, quantized)
        self.assertLess(quantized, wrong)

    def test_cents_off_reaches_matcher(self):
        # Quantized notes sit a semitone above the song's intervals,
        # but cents_off shows a downward drift: fractional intervals
        # are ~2.7, not 3, so the true song's cost must drop versus
        # the same quantized notes with no cents information.
        from humto.melodies import Song
        song = Song(id="steps", title="Steps", segment="pop",
                    notes=tuple((m, 1.0) for m in [60, 62, 64, 66, 68]))
        other = Song(id="leaps", title="Leaps", segment="pop",
                     notes=tuple((m, 1.0) for m in [60, 65, 60, 65, 60]))
        matcher = Matcher([song, other])
        midis = [60, 63, 65, 67, 69]
        plain = [Note(midi=m, start=0, end=0.45) for m in midis]
        drifted = [Note(midi=m, start=0, end=0.45, cents_off=c)
                   for m, c in zip(midis, [49, 20, -10, -40, -40])]
        cost_plain = matcher.identify(plain)[0].cost
        top = matcher.identify(drifted)
        self.assertEqual(top[0].song.id, "steps")
        self.assertLess(top[0].cost, cost_plain)

    def test_variant_grams_cover_ambiguous_readings(self):
        grams = _variant_grams([2.6, 2.6, 0.1])
        self.assertIn(("e", 2, 2), grams)   # floor reading
        self.assertIn(("e", 3, 3), grams)   # ceil reading
        self.assertIn(("e", 2, 2, 0), grams)
        # Unambiguous intervals generate only their rounded reading.
        self.assertEqual(_variant_grams([2.1, -1.1]),
                         {("e", 2, -1)})


class TestEnsemble(unittest.TestCase):
    """Gated coarse-segmentation fusion (2026-12-27)."""

    def setUp(self):
        self.matcher = Matcher(SEED_SONGS)
        self.exact = notes_from([m for m, _ in BY_ID["twinkle"].notes[:12]])
        # Wide-leap scramble: fits nothing, top confidence ~0.05.
        self.garbage = notes_from([56, 76, 57, 57, 55, 69, 55, 79, 79, 63])

    def test_confident_base_ignores_coarse(self):
        # Gate: a confident default reading is returned untouched, so
        # a coarse reading that eats fast melody cannot hurt it.
        top = self.matcher.identify_ensemble(self.exact, self.garbage)
        self.assertEqual(top[0].song.id, "twinkle")
        self.assertGreaterEqual(top[0].confidence,
                                Matcher.ENSEMBLE_GATE)
        base = self.matcher.identify(self.exact)
        self.assertEqual([m.song.id for m in top],
                         [m.song.id for m in base])
        self.assertEqual([m.confidence for m in top],
                         [m.confidence for m in base])

    def test_unconfident_base_recovers_via_coarse(self):
        # Scrambled default reading has no clear winner; the exact
        # coarse reading must win the fusion (scaled by 0.85).
        base = self.matcher.identify(self.garbage)
        self.assertLess(base[0].confidence, Matcher.ENSEMBLE_GATE)
        top = self.matcher.identify_ensemble(self.garbage, self.exact)
        self.assertEqual(top[0].song.id, "twinkle")
        self.assertAlmostEqual(
            top[0].confidence,
            Matcher.COARSE_CONF_WEIGHT
            * self.matcher.identify(self.exact)[0].confidence,
            places=9)

    def test_whistled_hum_identified_via_wide(self):
        # Whistling lives at 1-3 kHz, above the narrow track's
        # 1200 Hz ceiling: its notes fold down an octave
        # inconsistently and the narrow reading loses the song.
        # The wide hypothesis must recover it (2027-01-02:
        # whistle proxy +19 st top-1 31 -> 54/60, +24: 13 -> 48).
        song = BY_ID["ode-to-joy"]
        notes = [(m + 24, d) for m, d in song.notes[:14]]
        total = sum(d for _, d in notes) * 0.45 + 0.2
        x = np.zeros(int(total * SR))
        cur = 0.05
        for midi, beats in notes:
            dur = beats * 0.45
            n = int(dur * SR)
            t = np.arange(n) / SR
            f0 = 440.0 * 2 ** ((midi - 69) / 12.0)
            env = np.ones(n)
            atk, rel = min(n, int(0.03 * SR)), min(n, int(0.05 * SR))
            env[:atk] *= np.linspace(0, 1, atk)
            env[-rel:] *= np.linspace(1, 0.25, rel)
            start = int(cur * SR)
            x[start:start + n] += 0.5 * np.sin(2 * np.pi * f0 * t) * env
            cur += dur
        base, coarse, wide = extract_hypotheses(x.astype(np.float32), SR)
        self.assertGreaterEqual(len(wide), 10)
        self.assertGreater(
            sum(n.midi > Matcher.WIDE_HIGH_MIDI for n in wide),
            len(wide) // 2)
        top = self.matcher.identify_ensemble(base, coarse, wide)
        self.assertEqual(top[0].song.id, "ode-to-joy")

    def test_low_wide_reading_is_ignored(self):
        # Wide notes at singing pitch are the narrow line heard
        # twice, not a whistle: gate shut, base returned untouched
        # even when the wide reading is garbage.
        top = self.matcher.identify_ensemble(self.exact, self.garbage,
                                             self.garbage)
        base = self.matcher.identify(self.exact)
        self.assertEqual([m.song.id for m in top],
                         [m.song.id for m in base])
        self.assertEqual([m.confidence for m in top],
                         [m.confidence for m in base])

    def test_identical_coarse_is_base(self):
        top = self.matcher.identify_ensemble(self.garbage,
                                             list(self.garbage))
        base = self.matcher.identify(self.garbage)
        self.assertEqual([m.song.id for m in top],
                         [m.song.id for m in base])

    def test_hypotheses_share_one_track(self):
        rng = np.random.default_rng(7)
        audio, _meta = synthesize_hum(BY_ID["ode-to-joy"], "bad", rng)
        base, coarse, wide = extract_hypotheses(audio, SR)
        self.assertGreaterEqual(len(base), 5)
        self.assertGreaterEqual(len(coarse), 3)
        # Coarse segmentation merges more: never wildly more notes.
        self.assertLessEqual(len(coarse), len(base) + 2)
        # A sung-range hum's wide track hears the same line, not a
        # high one: the ensemble's wide gate stays shut for it.
        self.assertTrue(all(n.midi <= Matcher.WIDE_HIGH_MIDI
                            for n in wide) or not wide)


class TestVectorizedDP(unittest.TestCase):
    def test_np_matches_reference_on_random_inputs(self):
        rng = np.random.default_rng(42)
        for _ in range(300):
            m = int(rng.integers(1, 20))
            n = int(rng.integers(0, 60))
            # fractional query intervals (cents-aware matching)
            q_int = [float(x) for x in rng.uniform(-14, 15, m)]
            r_int = [int(x) for x in rng.integers(-14, 15, n)]
            # sprinkle repeats and octave jumps, the cheap-cost paths
            q_int = [0.0 if rng.random() < 0.3 else v for v in q_int]
            r_int = [0 if rng.random() < 0.3 else v for v in r_int]
            q_rhy = [float(x) for x in rng.uniform(-2, 2, m)]
            r_rhy = [float(x) for x in rng.uniform(-2, 2, n)]
            expected = align_cost(q_int, q_rhy, r_int, r_rhy)
            got = _align_cost_np(q_int, q_rhy, _RefArrays(r_int, r_rhy))
            self.assertAlmostEqual(got, expected, places=9)


class TestBatchedDP(unittest.TestCase):
    def test_batched_matches_reference_on_random_inputs(self):
        rng = np.random.default_rng(7)
        for _ in range(60):
            m = int(rng.integers(1, 20))
            q_int = [float(x) for x in rng.uniform(-14, 15, m)]
            q_int = [0.0 if rng.random() < 0.3 else v for v in q_int]
            q_rhy = [float(x) for x in rng.uniform(-2, 2, m)]
            refs, expected = [], []
            for _ in range(40):  # >1 chunk-worth of lengths incl. empty
                n = int(rng.integers(0, 80))
                r_int = [int(x) for x in rng.integers(-14, 15, n)]
                r_int = [0 if rng.random() < 0.3 else v for v in r_int]
                r_rhy = [float(x) for x in rng.uniform(-2, 2, n)]
                refs.append(_RefArrays(r_int, r_rhy))
                expected.append(align_cost(q_int, q_rhy, r_int, r_rhy))
            got = _align_costs_batched(q_int, q_rhy, refs)
            for g, e in zip(got, expected):
                self.assertAlmostEqual(g, e, places=9)

    def test_octave_displacement_cost(self):
        # Interval off by exactly an octave pays OCTAVE_COST, not 0.
        self.assertAlmostEqual(
            align_cost([14], [0.0], [2], [0.0]), OCTAVE_COST, places=9)
        self.assertAlmostEqual(
            _align_costs_batched([14], [0.0], [_RefArrays([2], [0.0])])[0],
            OCTAVE_COST, places=9)


class TestCollapse(unittest.TestCase):
    def test_collapse_sums_durations(self):
        midis, durs = _collapse([60, 60, 60, 62, 62, 60], [1, 1, 2, 0.5, 0.5, 1])
        self.assertEqual(midis, [60, 62, 60])
        self.assertEqual(durs, [4, 1.0, 1])

    def test_repeat_split_invariance(self):
        # Reference with re-articulated repeats; query with repeats merged
        # by segmentation (and vice versa) must identify identically.
        from humto.melodies import Song
        ref = Song(id="rep", title="Rep", segment="pop",
                   notes=tuple((m, 1.0) for m in
                               [60, 60, 60, 64, 64, 67, 67, 67, 64, 62, 62, 60]))
        other = Song(id="oth", title="Oth", segment="pop",
                     notes=tuple((m, 1.0) for m in
                                 [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65]))
        matcher = Matcher([ref, other])
        merged = [Note(midi=m, start=0, end=d) for m, d in
                  zip([60, 64, 67, 64, 62, 60], [2.7, 1.8, 2.7, 0.9, 1.8, 0.9])]
        split = notes_from([60, 60, 60, 64, 64, 67, 67, 67, 64, 62, 62, 60], dur=0.3)
        self.assertEqual(matcher.identify(merged)[0].song.id, "rep")
        self.assertEqual(matcher.identify(split)[0].song.id, "rep")
        self.assertAlmostEqual(matcher.identify(merged)[0].cost,
                               matcher.identify(split)[0].cost, places=9)

    def test_all_same_pitch_query_no_match(self):
        matcher = Matcher(SEED_SONGS)
        self.assertEqual(matcher.identify(notes_from([60, 60, 60, 60])), [])


class TestHook(unittest.TestCase):
    def test_finds_repeated_passage(self):
        rng = np.random.default_rng(3)
        verse = [(int(57 + rng.integers(0, 12)), 0.5) for _ in range(40)]
        chorus = [(72, 1.0), (71, 1.0), (69, 1.0), (67, 2.0),
                  (69, 1.0), (71, 1.0), (72, 2.0), (74, 1.0),
                  (72, 1.0), (71, 1.0), (69, 1.0), (67, 2.0)]
        notes = verse + chorus + verse[:20] + chorus + verse
        start, length = find_hook(notes)
        # window should overlap a chorus occurrence substantially
        overlap = max(
            len(set(range(start, start + length)) & set(range(c, c + len(chorus))))
            for c in (40, 40 + len(chorus) + 20)
        )
        self.assertGreaterEqual(overlap, 8)
        self.assertGreaterEqual(length, 10)

    def test_short_song_returns_whole(self):
        notes = [(60, 1.0)] * 6
        self.assertEqual(find_hook(notes), (0, 6))

    def test_synth_hook_mode_meta(self):
        rng = np.random.default_rng(9)
        audio, meta = synthesize_hum(BY_ID["ode-to-joy"], "good", rng,
                                     excerpt_mode="hook")
        self.assertEqual(meta["excerpt_mode"], "hook")
        self.assertGreater(len(audio), SR)


class TestPrefilter(unittest.TestCase):
    def test_catalog_scale_prefilter(self):
        import random
        from humto.melodies import Song
        rng = random.Random(5)
        distractors = []
        for i in range(800):
            pitch = rng.randint(57, 72)
            notes = []
            for _ in range(rng.randint(16, 32)):
                notes.append((pitch, 1.0))
                pitch = max(48, min(84, pitch + rng.choice([0, 2, -2, 3, -3, 5, -5])))
            distractors.append(Song(id=f"d{i}", title=f"D{i}", segment="folk",
                                    notes=tuple(notes)))
        matcher = Matcher(SEED_SONGS + distractors)
        self.assertTrue(matcher._index)  # pre-filter engaged
        song = BY_ID["fur-elise"]
        midis = [m for m, _ in song.notes[:14]]
        top = matcher.identify(notes_from(midis, dur=0.25))
        self.assertEqual(top[0].song.id, "fur-elise")
        # Catalog-scale ranking subtracts the gram-overlap bonus and
        # adds the impostor run penalty (this exact excerpt's run
        # fraction is 1.0, so the full RUN_PENALTY applies); the bonus
        # keeps the score below cost/interval + RUN_PENALTY.
        self.assertLess(top[0].score,
                        top[0].cost_per_interval + Matcher.RUN_PENALTY)

    def test_exhaustive_when_pool_cap_does_not_bind(self):
        # DB above the pre-filter floor but below the pool cap: a song
        # sharing no gram with the query must still be reachable by DP.
        import random
        from humto.melodies import Song
        rng = random.Random(11)
        distractors = []
        for i in range(600):
            pitch = rng.randint(57, 72)
            notes = []
            for _ in range(24):
                notes.append((pitch, 1.0))
                pitch = max(48, min(84, pitch + rng.choice([2, -2, 3, -3])))
            distractors.append(Song(id=f"d{i}", title=f"D{i}",
                                    segment="folk", notes=tuple(notes)))
        target = Song(id="target", title="Target", segment="folk",
                      notes=tuple((m, 1.0) for m in
                                  [60, 71, 59, 72, 58, 73, 57, 74, 56, 75]))
        matcher = Matcher(distractors + [target])
        self.assertTrue(matcher._index)
        self.assertLessEqual(len(matcher.songs),
                             Matcher.PREFILTER_CANDIDATES)
        top = matcher.identify(notes_from(
            [60, 71, 59, 72, 58, 73, 57, 74, 56, 75], dur=0.25))
        self.assertEqual(top[0].song.id, "target")


class TestSynth(unittest.TestCase):
    def test_deterministic_with_seed(self):
        a, _ = synthesize_hum(BY_ID["twinkle"], "bad", np.random.default_rng(3))
        b, _ = synthesize_hum(BY_ID["twinkle"], "bad", np.random.default_rng(3))
        self.assertTrue(np.array_equal(a, b))

    def test_variants_render(self):
        for var in ("good", "bad", "offkey"):
            audio, meta = synthesize_hum(BY_ID["tum-hi-ho"], var, np.random.default_rng(1))
            self.assertGreater(len(audio), SR)  # > 1s
            self.assertEqual(meta["variant"], var)

    def test_performed_notes_ground_truth(self):
        # Extraction error must be measurable separately from matcher
        # error: meta carries the notes actually rendered.
        audio, meta = synthesize_hum(BY_ID["twinkle"], "bad",
                                     np.random.default_rng(7))
        perf = meta["performed_notes"]
        self.assertGreaterEqual(len(perf), 5)
        self.assertTrue(all(len(n) == 2 and n[1] > 0 for n in perf))
        # extract_notes passes segmentation kwargs through.
        notes = extract_notes(audio, SR, min_note_s=0.05)
        self.assertGreaterEqual(len(notes), 3)


class TestMidi(unittest.TestCase):
    def test_roundtrip_and_extract(self):
        melody = [(60, 1.0), (64, 1.0), (67, 2.0), (64, 1.0), (60, 2.0)]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.mid")
            write_midi(path, melody)
            mf = read_midi(path)
        self.assertEqual(extract_melody(mf), melody)

    def test_named_melody_track_beats_dense_accompaniment(self):
        # Regression (2026-12-19): the old densest-track heuristic picked
        # piano/guitar accompaniment over the named MELODY track 90% of
        # the time. A sparse monophonic vocal line must win.
        notes = []
        # Track 0 "Piano": dense polyphonic chords, many singable notes.
        for i in range(200):
            for p in (60, 64, 67):
                notes.append(MidiNote(i * 240, i * 240 + 240, p, 0, 0))
        # Track 1 "MELODY": sparse stepwise vocal line.
        vocal = [72, 74, 76, 74, 72, 69, 72, 74, 76, 79, 76, 74, 72, 72]
        for i, p in enumerate(vocal):
            notes.append(MidiNote(i * 960, i * 960 + 960, p, 1, 1))
        mf = MidiFile(ticks_per_beat=480, notes=notes, n_tracks=2,
                      track_names={0: "Piano", 1: "MELODY"},
                      programs={(0, 0): 0, (1, 1): 53})
        candidates = extract_candidates(mf)
        self.assertEqual(candidates[0].track, 1)
        self.assertEqual([p for p, _ in extract_melody(mf)], vocal)

    def test_unnamed_monophonic_line_beats_polyphonic_accompaniment(self):
        notes = []
        for i in range(200):  # unnamed arpeggio/chord track
            for p in (55, 62, 67, 71):
                notes.append(MidiNote(i * 240, i * 240 + 240, p, 0, 0))
        line = [69, 71, 72, 71, 69, 67, 69, 71, 72, 74, 72, 71, 69, 69]
        for i, p in enumerate(line):
            notes.append(MidiNote(i * 960, i * 960 + 960, p, 1, 1))
        mf = MidiFile(ticks_per_beat=480, notes=notes, n_tracks=2)
        self.assertEqual(extract_candidates(mf)[0].track, 1)

    def test_parse_captures_track_name_and_program(self):
        import struct
        def varlen(v):
            out = [v & 0x7F]
            v >>= 7
            while v:
                out.append((v & 0x7F) | 0x80)
                v >>= 7
            return bytes(reversed(out))
        name = b"MELODY"
        events = (varlen(0) + b"\xff\x03" + varlen(len(name)) + name
                  + varlen(0) + bytes([0xC0, 53])
                  + varlen(0) + bytes([0x90, 72, 90])
                  + varlen(480) + bytes([0x80, 72, 0])
                  + varlen(0) + b"\xff\x2f\x00")
        data = (b"MThd" + struct.pack(">IHHH", 6, 1, 1, 480)
                + b"MTrk" + struct.pack(">I", len(events)) + events)
        mf = parse_midi(data)
        self.assertEqual(mf.track_names, {0: "MELODY"})
        self.assertEqual(mf.programs, {(0, 0): 53})
        self.assertEqual(len(mf.notes), 1)


class TestCatalog(unittest.TestCase):
    def test_load_catalog_roundtrip(self):
        import json
        from humto.catalog import load_catalog
        rows = [{"id": "a--b", "title": "B", "artist": "A", "segment": "catalog",
                 "notes": [[60, 1.0], [64, 1.0], [67, 2.0]]}]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "catalog.jsonl")
            with open(path, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            songs = load_catalog(path)
        self.assertEqual(len(songs), 1)
        self.assertEqual(songs[0].title, "B — A")
        self.assertEqual(songs[0].notes[2], (67, 2.0))

    def test_binary_catalog_roundtrip_exact(self):
        from humto.catalog import load_catalog, save_catalog_binary
        from humto.melodies import Song
        songs = [
            Song(id="a--b", title="B — A", segment="catalog",
                 notes=((60, 0.492), (64, 1.0), (67, 2.0)), verified=False),
            Song(id="c--d", title="D — C", segment="catalog",
                 notes=(), verified=False),
        ]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "catalog.npz")
            save_catalog_binary(path, songs)
            loaded = load_catalog(path)
        self.assertEqual(loaded, songs)

    def test_load_matcher_flat_matches_tuple_path(self):
        # Flat init (2026-12-28) must build the identical refs/index
        # as Matcher(load_catalog(...)), including empty/short songs
        # and repeated-note collapsing at song boundaries.
        from humto.catalog import (load_catalog, load_matcher,
                                   save_catalog_binary)
        from humto.melodies import Song
        rng = np.random.default_rng(17)
        songs = []
        for i in range(600):  # > PREFILTER_MIN_DB: gram index built
            n = int(rng.integers(0, 40))
            midis = rng.integers(55, 80, size=n)
            songs.append(Song(
                id=f"s{i}", title=f"S{i}", segment="catalog",
                notes=tuple((int(m), float(rng.choice([0.5, 1.0, 2.0])))
                            for m in midis),
                verified=False))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "catalog.npz")
            save_catalog_binary(path, songs)
            fast = load_matcher(SEED_SONGS, path)
            slow = Matcher(SEED_SONGS + load_catalog(path))
        self.assertEqual(set(fast._index), set(slow._index))
        for gram, (postings, w) in fast._index.items():
            p2, w2 = slow._index[gram]
            self.assertTrue(np.array_equal(postings, p2))
            self.assertAlmostEqual(w, w2, places=12)
        self.assertTrue(np.array_equal(fast._distinct_grams,
                                       slow._distinct_grams))
        for a, b in zip(fast._ref_np, slow._ref_np):
            self.assertTrue(np.array_equal(a.r_int, b.r_int))
            self.assertTrue(np.array_equal(a.r_rhy, b.r_rhy))
            self.assertTrue(np.allclose(a.prefix_skip, b.prefix_skip,
                                        atol=1e-9))
            self.assertEqual((a.r_min, a.r_max), (b.r_min, b.r_max))
        notes = notes_from([m for m, _ in SEED_SONGS[0].notes[:12]])
        self.assertEqual(
            [(m.song.id, m.confidence) for m in fast.identify(notes)],
            [(m.song.id, m.confidence) for m in slow.identify(notes)])

    def test_flat_misalignment_rejected(self):
        with self.assertRaises(ValueError):
            Matcher(SEED_SONGS, flat=([60], [1.0], [1]))


class TestIngestDedupe(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        import ingest
        self.ingest = ingest

    def _row(self, title, midis):
        return {"id": title, "title": title, "artist": "A",
                "segment": "catalog",
                "notes": [[m, 1.0] for m in midis]}

    def test_exact_duplicates_collapse_to_clean_title(self):
        melody = [60, 62, 64, 65, 67, 65, 64, 62]
        rows = [self._row("Song.2", melody),
                self._row("Song", melody),
                self._row("Song.1", [m + 5 for m in melody]),  # transposed
                self._row("Other", [60, 64, 67, 64, 60, 64, 67, 64])]
        kept, dropped = self.ingest.dedupe_melodies(rows)
        self.assertEqual(dropped, 2)
        self.assertEqual([r["title"] for r in kept], ["Song", "Other"])

    def test_repeated_notes_do_not_hide_duplicates(self):
        rows = [self._row("A", [60, 60, 62, 64, 65, 67, 65, 64]),
                self._row("B", [60, 62, 62, 64, 65, 67, 65, 64])]
        kept, dropped = self.ingest.dedupe_melodies(rows)
        self.assertEqual((len(kept), dropped), (1, 1))

    def test_near_duplicates_merge_only_when_melodies_similar(self):
        base = [60, 62, 64, 65, 67, 69, 67, 65, 64, 62, 64, 65,
                67, 65, 64, 62, 60, 62, 64, 65]
        near = base[:-1] + [63]  # same song, one note extracted differently
        other_arrangement = [60, 67, 64, 67, 60, 67, 64, 67,
                             62, 69, 65, 69, 62, 69, 65, 69]
        rows = [self._row("Song.1", near), self._row("Song", base)]
        kept, dropped = self.ingest.merge_near_duplicates(rows)
        self.assertEqual((len(kept), dropped), (1, 1))
        self.assertEqual(kept[0]["title"], "Song")
        rows = [self._row("Song", base),
                self._row("Song.1", other_arrangement)]
        kept, dropped = self.ingest.merge_near_duplicates(rows)
        self.assertEqual((len(kept), dropped), (2, 0))

    def test_plausible_rejects_degenerate(self):
        self.assertFalse(self.ingest.plausible([(60, 1.0)] * 20))
        self.assertFalse(self.ingest.plausible(
            [(60 + (i % 2), 1.0) for i in range(20)]))
        self.assertTrue(self.ingest.plausible(
            [(60 + (i % 8), 1.0) for i in range(24)]))


class TestHumanGateHarness(unittest.TestCase):
    def test_title_matches_loose(self):
        from benchmark_human import title_matches
        self.assertTrue(title_matches("Tum Hi Ho (Aashiqui 2)", "Tum Hi Ho"))
        self.assertTrue(title_matches("Love Me Do — The Beatles", "Love Me Do"))
        self.assertFalse(title_matches("Love Me Do — The Beatles", "Yesterday"))
        self.assertFalse(title_matches("anything", ""))

    def test_acr_signature_deterministic(self):
        from benchmark_human import acr_signature
        sig = acr_signature("key", "secret", 1700000000)
        self.assertEqual(sig, acr_signature("key", "secret", 1700000000))
        self.assertNotEqual(sig, acr_signature("key", "secret", 1700000001))


class TestSeedDb(unittest.TestCase):
    def test_db_shape(self):
        self.assertGreaterEqual(len(SEED_SONGS), 40)
        segments = {s.segment for s in SEED_SONGS}
        self.assertEqual(segments, {"pop", "classical", "bollywood", "folk"})
        for s in SEED_SONGS:
            self.assertGreaterEqual(len(s.notes), 7, s.id)


class TestLongestTolerantRun(unittest.TestCase):
    def test_exact_and_tolerant(self):
        ref = np.array([2, 2, -4, 5, 5, -2])
        self.assertEqual(_longest_tolerant_run([2.0, 2.0, -4.0], ref), 3)
        # Within 0.6 semitones counts; 0.7 off breaks the run.
        self.assertEqual(_longest_tolerant_run([2.5, 1.5, -3.5], ref), 3)
        self.assertEqual(_longest_tolerant_run([2.7, 2.0, -4.0], ref), 2)
        # Run must be contiguous in both sequences.
        self.assertEqual(_longest_tolerant_run([5.0, -4.0], ref), 1)
        self.assertEqual(_longest_tolerant_run([], ref), 0)
        self.assertEqual(
            _longest_tolerant_run([2.0], np.empty(0, dtype=np.int64)), 0)


class TestSubRunFracs(unittest.TestCase):
    """Backtraced longest uninterrupted-substitution run (2026-12-25)."""

    def test_exact_match_is_full_run(self):
        ref = _RefArrays([2, 2, -4, 5], [0.0] * 4)
        self.assertEqual(
            _sub_run_fracs([2.0, 2.0, -4.0, 5.0], [0.0] * 4, [ref]), [1.0])

    def test_ref_skip_interrupts_run(self):
        # Extra reference interval in the middle: optimal path skips it
        # (0.45) rather than substituting badly, splitting the run 2/2.
        ref = _RefArrays([2, 2, 9, -4, 5], [0.0] * 5)
        frac = _sub_run_fracs([2.0, 2.0, -4.0, 5.0], [0.0] * 4, [ref])[0]
        self.assertEqual(frac, 0.5)

    def test_empty_ref_and_query(self):
        empty = _RefArrays([], [])
        ref = _RefArrays([2, -2], [0.0, 0.0])
        self.assertEqual(_sub_run_fracs([2.0], [0.0], [empty, ref]),
                         [0.0, 1.0])
        self.assertEqual(_sub_run_fracs([], [], [ref]), [0.0])

    def test_batched_matches_single_on_random(self):
        rng = np.random.default_rng(20261225)
        refs = []
        for _ in range(80):  # > one 64-chunk, varied lengths incl. empty
            n = int(rng.integers(0, 60))
            refs.append(_RefArrays(
                rng.integers(-12, 13, size=n).tolist(),
                rng.normal(0, 0.5, size=n).tolist()))
        q_int = (rng.integers(-7, 8, size=18)
                 + rng.normal(0, 0.3, size=18)).tolist()
        q_rhy = rng.normal(0, 0.5, size=18).tolist()
        batched = _sub_run_fracs(q_int, q_rhy, refs)
        singles = [_sub_run_fracs(q_int, q_rhy, [r])[0] for r in refs]
        self.assertEqual(batched, singles)
        self.assertTrue(all(0.0 <= f <= 1.0 for f in batched))


class TestServer(unittest.TestCase):
    """POST /v1/identify-hum over a real socket on an ephemeral port."""

    @classmethod
    def setUpClass(cls):
        import http.client
        import io
        import threading
        import wave as wave_mod

        from humto.server import IdentifyServer

        cls.http = http.client
        cls.server = IdentifyServer(("127.0.0.1", 0), Matcher(SEED_SONGS),
                                    api_keys={"test-key"})
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()
        # A synthesized good hum of Ode to Joy, as WAV bytes.
        rng = np.random.default_rng(7)
        audio, _ = synthesize_hum(BY_ID["ode-to-joy"], "good", rng)
        buf = io.BytesIO()
        with wave_mod.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
            w.writeframes(pcm.tobytes())
        cls.hum_wav = buf.getvalue()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method, path, body=None, headers=None):
        import json as json_mod

        conn = self.http.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        payload = json_mod.loads(resp.read())
        conn.close()
        return resp.status, payload

    def test_healthz(self):
        status, payload = self.request("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["songs"], len(SEED_SONGS))
        self.assertEqual(payload["auth"], "api-key")

    def test_identify_good_hum(self):
        status, payload = self.request(
            "POST", "/v1/identify-hum?top_k=3", body=self.hum_wav,
            headers={"X-API-Key": "test-key"})
        self.assertEqual(status, 200)
        self.assertEqual(len(payload["matches"]), 3)
        self.assertEqual(payload["matches"][0]["id"], "ode-to-joy")
        self.assertGreater(payload["matches"][0]["confidence"], 0.5)
        self.assertGreaterEqual(payload["notes_extracted"], 3)

    def test_auth_required(self):
        status, payload = self.request("POST", "/v1/identify-hum",
                                       body=self.hum_wav)
        self.assertEqual(status, 401)
        self.assertEqual(payload["error"]["code"], "unauthorized")
        status, _ = self.request("POST", "/v1/identify-hum",
                                 body=self.hum_wav,
                                 headers={"X-API-Key": "wrong"})
        self.assertEqual(status, 401)

    def test_invalid_audio(self):
        status, payload = self.request(
            "POST", "/v1/identify-hum", body=b"not audio at all",
            headers={"X-API-Key": "test-key"})
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "invalid_audio")

    def test_identify_m4a_and_mp3(self):
        # Phone hums are m4a, not WAV: the API decodes via ffmpeg.
        import shutil
        import subprocess

        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg not installed")
        import os
        import tempfile

        for ext, codec in (("m4a", "aac"), ("mp3", "libmp3lame")):
            # Encode via a temp file: the mp4 muxer needs a seekable
            # output (decoding from a pipe, the production path, is fine).
            with tempfile.TemporaryDirectory() as td:
                src = os.path.join(td, "hum.wav")
                dst = os.path.join(td, f"hum.{ext}")
                with open(src, "wb") as f:
                    f.write(self.hum_wav)
                proc = subprocess.run(
                    ["ffmpeg", "-v", "error", "-y", "-i", src,
                     "-c:a", codec, dst],
                    capture_output=True, timeout=30)
                self.assertEqual(proc.returncode, 0, proc.stderr[:200])
                with open(dst, "rb") as f:
                    body = f.read()
            status, payload = self.request(
                "POST", "/v1/identify-hum?top_k=3", body=body,
                headers={"X-API-Key": "test-key"})
            self.assertEqual(status, 200, payload)
            self.assertEqual(payload["matches"][0]["id"], "ode-to-joy")

    def test_too_few_notes(self):
        import io
        import wave as wave_mod

        buf = io.BytesIO()
        with wave_mod.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(np.zeros(SR * 2, dtype=np.int16).tobytes())
        status, payload = self.request(
            "POST", "/v1/identify-hum", body=buf.getvalue(),
            headers={"X-API-Key": "test-key"})
        self.assertEqual(status, 422)
        self.assertEqual(payload["error"]["code"], "too_few_notes")

    def test_bad_top_k_and_routes(self):
        status, _ = self.request("POST", "/v1/identify-hum?top_k=99",
                                 body=self.hum_wav,
                                 headers={"X-API-Key": "test-key"})
        self.assertEqual(status, 400)
        status, _ = self.request("GET", "/nope")
        self.assertEqual(status, 404)
        status, _ = self.request("GET", "/v1/identify-hum")
        self.assertEqual(status, 405)


if __name__ == "__main__":
    unittest.main()
