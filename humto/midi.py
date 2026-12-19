"""Minimal Standard MIDI File reader/writer + lead-melody extraction.

This is the bridge to a real reference catalog: Lakh MIDI (~176k songs)
and similar corpora give melodies directly, no audio licensing needed.

Extraction heuristic v2 (2026-12-19): candidate units are
(track, channel) groups, scored as likeliest *sung lead* by track name
("MELODY"/"Voice" vs "STEEL GTR"/"Piano"), GM program (voice/flute vs
bass/piano/guitar), monophony (a vocal line is one note at a time;
accompaniment is polyphonic), stepwise motion, singable range, and
plausible note density. The v1 heuristic -- most singable note-ons --
picked the densest accompaniment track: on a 500-file clean_midi
sample with an explicitly named melody/vocal track, v1 chose that
track only 8/154 times (5%), so most catalog references were piano/
guitar top-lines, not the line a person hums. The synthesized-proxy
benchmark cannot see that error (queries derive from the same wrong
reference); named-track agreement is the measurable proxy for it.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field


@dataclass
class MidiNote:
    start_tick: int
    end_tick: int
    pitch: int
    channel: int
    track: int


@dataclass
class MidiFile:
    ticks_per_beat: int
    notes: list[MidiNote]
    n_tracks: int
    # track index -> track/instrument name (meta 0x03/0x04), if present
    track_names: dict[int, str] = field(default_factory=dict)
    # (track, channel) -> first GM program number seen
    programs: dict[tuple[int, int], int] = field(default_factory=dict)


def _read_varlen(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    while True:
        b = data[pos]
        pos += 1
        value = (value << 7) | (b & 0x7F)
        if not (b & 0x80):
            return value, pos


def read_midi(path: str) -> MidiFile:
    with open(path, "rb") as f:
        data = f.read()
    return parse_midi(data)


def parse_midi(data: bytes) -> MidiFile:
    if data[:4] != b"MThd":
        raise ValueError("not a MIDI file (missing MThd)")
    header_len = struct.unpack(">I", data[4:8])[0]
    _fmt, n_tracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        raise ValueError("SMPTE time division not supported")
    pos = 8 + header_len
    notes: list[MidiNote] = []
    track_names: dict[int, str] = {}
    programs: dict[tuple[int, int], int] = {}
    track_idx = 0
    while pos + 8 <= len(data) and track_idx < n_tracks:
        chunk_type = data[pos : pos + 4]
        chunk_len = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        chunk = data[pos + 8 : pos + 8 + chunk_len]
        pos += 8 + chunk_len
        if chunk_type != b"MTrk":
            continue
        t_notes, t_name, t_programs = _parse_track(chunk, track_idx)
        notes.extend(t_notes)
        if t_name:
            track_names[track_idx] = t_name
        programs.update(t_programs)
        track_idx += 1
    return MidiFile(ticks_per_beat=division, notes=notes, n_tracks=n_tracks,
                    track_names=track_names, programs=programs)


def _parse_track(chunk: bytes, track_idx: int):
    notes: list[MidiNote] = []
    name = ""
    programs: dict[tuple[int, int], int] = {}
    active: dict[tuple[int, int], list[int]] = {}  # (channel, pitch) -> start ticks
    tick = 0
    pos = 0
    running_status = 0
    while pos < len(chunk):
        delta, pos = _read_varlen(chunk, pos)
        tick += delta
        if pos >= len(chunk):
            break
        status = chunk[pos]
        if status < 0x80:
            status = running_status  # running status: byte is data
        else:
            pos += 1
            if status < 0xF0:
                running_status = status
        if status == 0xFF:  # meta event
            meta_type = chunk[pos]
            pos += 1
            length, pos = _read_varlen(chunk, pos)
            if meta_type in (0x03, 0x04) and not name:  # track/instrument name
                name = chunk[pos:pos + length].decode(
                    "latin-1", "replace").strip()
            pos += length
        elif status in (0xF0, 0xF7):  # sysex
            length, pos = _read_varlen(chunk, pos)
            pos += length
        elif 0x80 <= status <= 0xEF:
            kind = status & 0xF0
            channel = status & 0x0F
            n_data = 1 if kind in (0xC0, 0xD0) else 2
            d1 = chunk[pos]
            d2 = chunk[pos + 1] if n_data == 2 else 0
            pos += n_data
            if kind == 0xC0:  # program change
                programs.setdefault((track_idx, channel), d1)
            elif kind == 0x90 and d2 > 0:
                active.setdefault((channel, d1), []).append(tick)
            elif kind == 0x80 or (kind == 0x90 and d2 == 0):
                starts = active.get((channel, d1))
                if starts:
                    start = starts.pop(0)
                    notes.append(MidiNote(start, tick, d1, channel, track_idx))
        else:
            break  # unknown status; bail on this track
    for (channel, pitch), starts in active.items():
        for start in starts:
            notes.append(MidiNote(start, tick, pitch, channel, track_idx))
    return notes, name, programs


# --- lead-melody candidate scoring -------------------------------------

_MELODY_NAME = re.compile(
    r"\b(melody|melodie|vocal|vocals|voice|vox|sing|singing|lyrics?|"
    r"main\s*theme|theme)\b", re.I)
_LEAD_NAME = re.compile(r"\blead\b", re.I)
_ANTI_NAME = re.compile(
    r"\b(bass|drums?|perc\w*|piano|guitar|gtr|chords?|pad|strings?|"
    r"brass|organ|accomp\w*|rhythm|arp\w*|banjo|horns?|sax|trumpet|"
    r"flute|violin|cello|harp|synth|keyboard|keys|epiano|e\.piano)\b",
    re.I)

# GM programs: voice-like / single-line lead vs accompaniment families.
_VOICE_PROGRAMS = {52, 53, 54}            # choir aahs, voice oohs, synth voice
_LEAD_PROGRAMS = {56, 57, 64, 65, 66, 67, 68, 69, 71, 72, 73, 74, 75}
_BASS_PROGRAMS = set(range(32, 40))
_ACCOMP_PROGRAMS = (set(range(0, 8)) | set(range(24, 32))
                    | {48, 49, 50, 51} | set(range(88, 104)))


def _name_score(name: str) -> float:
    if not name:
        return 0.0
    if _MELODY_NAME.search(name):
        # "Melody Guitar" style names are accompaniment playing the tune;
        # still better than a plain accompaniment track, worse than vocal.
        return 3.0 if _ANTI_NAME.search(name) else 6.0
    if _LEAD_NAME.search(name):
        return 1.0 if _ANTI_NAME.search(name) else 3.0
    if _ANTI_NAME.search(name):
        return -4.0
    return 0.0


def _program_score(program: int | None) -> float:
    if program is None:
        return 0.0
    if program in _VOICE_PROGRAMS:
        return 2.0
    if program in _LEAD_PROGRAMS:
        return 1.0
    if program in _BASS_PROGRAMS:
        return -3.0
    if program in _ACCOMP_PROGRAMS:
        return -1.0
    return 0.0


def _monophonic(notes: list[MidiNote]) -> list[MidiNote]:
    """Highest note at each onset wins; truncate at the next onset."""
    ordered = sorted(notes, key=lambda n: (n.start_tick, -n.pitch))
    melody: list[MidiNote] = []
    for n in ordered:
        if melody and n.start_tick == melody[-1].start_tick:
            continue  # lower chord tone at same onset
        if melody and n.start_tick < melody[-1].end_tick:
            melody[-1] = MidiNote(melody[-1].start_tick, n.start_tick,
                                  melody[-1].pitch, melody[-1].channel,
                                  melody[-1].track)
        melody.append(n)
    return melody


@dataclass
class MelodyCandidate:
    track: int
    channel: int
    name: str
    program: int | None
    score: float
    melody: list[tuple[int, float]]  # [(midi, beats)]


def _candidate_score(mf: MidiFile, track: int, channel: int,
                     notes: list[MidiNote],
                     melody: list[MidiNote]) -> float:
    if len(melody) < 8:
        return -100.0 + len(melody)
    pitches = [n.pitch for n in melody]
    score = _name_score(mf.track_names.get(track, ""))
    score += _program_score(mf.programs.get((track, channel)))
    # Monophony: raw notes per distinct onset. Vocal line ~1.0,
    # piano/guitar accompaniment typically 2-4.
    onsets = len({n.start_tick for n in notes})
    polyphony = len(notes) / max(onsets, 1)
    score += 3.0 * max(0.0, 1.0 - (polyphony - 1.0))
    # Stepwise motion (a sung line moves mostly by step/small leap),
    # measured on run-length-collapsed pitches so a repeated-note
    # accompaniment pedal does not look perfectly stepwise.
    collapsed = [p for i, p in enumerate(pitches)
                 if i == 0 or p != pitches[i - 1]]
    intervals = [abs(collapsed[i + 1] - collapsed[i])
                 for i in range(len(collapsed) - 1)]
    if intervals:
        score += 3.0 * (sum(1 for v in intervals if v <= 5) / len(intervals))
    if len(set(collapsed)) < 4:
        score -= 2.0  # pedal/ostinato, not a sung line
    # Singable range.
    singable = sum(1 for p in pitches if 50 <= p <= 86) / len(pitches)
    score += 1.5 * singable
    median = sorted(pitches)[len(pitches) // 2]
    if 55 <= median <= 80:
        score += 1.0
    elif median < 48 or median > 86:
        score -= 2.0
    # Length: enough melody to identify, not a dense accompaniment stream.
    score += min(2.0, math.log2(max(len(collapsed), 1) / 32.0))
    if len(melody) > 600:
        score -= 2.0
    # Density: notes per beat over the track's span.
    tpb = mf.ticks_per_beat or 480
    span_beats = max((melody[-1].end_tick - melody[0].start_tick) / tpb, 1.0)
    density = len(melody) / span_beats
    if density > 3.0:
        score -= min(3.0, density - 3.0)
    return score


def extract_candidates(mf: MidiFile) -> list[MelodyCandidate]:
    """All (track, channel) groups as melody candidates, best first."""
    by_group: dict[tuple[int, int], list[MidiNote]] = {}
    for n in mf.notes:
        if n.channel == 9:  # GM percussion
            continue
        by_group.setdefault((n.track, n.channel), []).append(n)
    tpb = mf.ticks_per_beat or 480
    candidates = []
    for (track, channel), notes in by_group.items():
        mono = _monophonic(notes)
        candidates.append(MelodyCandidate(
            track=track, channel=channel,
            name=mf.track_names.get(track, ""),
            program=mf.programs.get((track, channel)),
            score=_candidate_score(mf, track, channel, notes, mono),
            melody=[(n.pitch, max((n.end_tick - n.start_tick) / tpb, 0.05))
                    for n in mono],
        ))
    candidates.sort(key=lambda c: -c.score)
    return candidates


def extract_melody(mf: MidiFile) -> list[tuple[int, float]]:
    """Monophonic lead melody as [(midi, beats)] from the likeliest track."""
    candidates = extract_candidates(mf)
    return candidates[0].melody if candidates else []


def write_midi(path: str, notes: list[tuple[int, float]], ticks_per_beat: int = 480) -> None:
    """Write a single-track MIDI file from [(midi, beats)] (for tests/fixtures)."""
    def varlen(v: int) -> bytes:
        out = [v & 0x7F]
        v >>= 7
        while v:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        return bytes(reversed(out))

    events = b""
    for pitch, beats in notes:
        ticks = int(round(beats * ticks_per_beat))
        events += varlen(0) + bytes([0x90, pitch, 90])
        events += varlen(ticks) + bytes([0x80, pitch, 0])
    events += varlen(0) + b"\xff\x2f\x00"
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_beat)
    track = b"MTrk" + struct.pack(">I", len(events)) + events
    with open(path, "wb") as f:
        f.write(header + track)
