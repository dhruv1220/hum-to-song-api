"""Minimal Standard MIDI File reader/writer + lead-melody extraction.

This is the bridge to a real reference catalog: Lakh MIDI (~176k songs)
and similar corpora give melodies directly, no audio licensing needed.
Extraction heuristic v1: pick the track with the most note-ons in a
singable range, then take the highest sounding note at each onset
(monophonic reduction). Good enough to seed a catalog; per-corpus tuning
comes with ingestion.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass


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
    track_idx = 0
    while pos + 8 <= len(data) and track_idx < n_tracks:
        chunk_type = data[pos : pos + 4]
        chunk_len = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        chunk = data[pos + 8 : pos + 8 + chunk_len]
        pos += 8 + chunk_len
        if chunk_type != b"MTrk":
            continue
        notes.extend(_parse_track(chunk, track_idx))
        track_idx += 1
    return MidiFile(ticks_per_beat=division, notes=notes, n_tracks=n_tracks)


def _parse_track(chunk: bytes, track_idx: int) -> list[MidiNote]:
    notes: list[MidiNote] = []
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
            pos += 1  # meta type
            length, pos = _read_varlen(chunk, pos)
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
            if kind == 0x90 and d2 > 0:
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
    return notes


def extract_melody(mf: MidiFile) -> list[tuple[int, float]]:
    """Monophonic lead melody as [(midi, beats)] from the likeliest track."""
    by_track: dict[int, list[MidiNote]] = {}
    for n in mf.notes:
        if n.channel == 9:  # GM percussion
            continue
        by_track.setdefault(n.track, []).append(n)
    if not by_track:
        return []

    def score(notes: list[MidiNote]) -> float:
        singable = [n for n in notes if 50 <= n.pitch <= 86]
        if not singable:
            return -1.0
        avg_pitch = sum(n.pitch for n in singable) / len(singable)
        return len(singable) * (1.0 + max(0.0, (avg_pitch - 60)) / 40.0)

    best = max(by_track.values(), key=score)
    # Highest note at each onset wins; drop notes overlapped by a later onset.
    best.sort(key=lambda n: (n.start_tick, -n.pitch))
    melody: list[MidiNote] = []
    for n in best:
        if melody and n.start_tick == melody[-1].start_tick:
            continue  # lower chord tone at same onset
        if melody and n.start_tick < melody[-1].end_tick:
            melody[-1] = MidiNote(melody[-1].start_tick, n.start_tick,
                                  melody[-1].pitch, melody[-1].channel, melody[-1].track)
        melody.append(n)
    tpb = mf.ticks_per_beat or 480
    return [(n.pitch, max((n.end_tick - n.start_tick) / tpb, 0.05)) for n in melody]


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
