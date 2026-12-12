"""Seed reference-melody database.

Melodies are hand-encoded note sequences (canonical key; matching is
interval-based so the key does not matter). This seed set exists to measure
the matcher pipeline end-to-end. It is NOT the production catalog: that comes
from MIDI-derived melodies (Lakh MIDI et al., see humto/midi.py) plus a
verified Bollywood catalog. Bollywood entries below are approximate hook
encodings entered from memory and flagged verified=False; they are only used
for the synthesized-proxy benchmark, where the query hum is generated from
the same encoding, so they measure pipeline robustness, not catalog fidelity.

Note-string format: space-separated tokens "NAME:BEATS", e.g. "Eb4:1.5".
"R:1" is a rest. Beats are relative (quarter note = 1).
"""

from __future__ import annotations

from dataclasses import dataclass

_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def parse_notes(spec: str) -> list[tuple[int | None, float]]:
    """Parse 'C4:1 Eb4:0.5 R:1' -> [(60, 1.0), (63, 0.5), (None, 1.0)]."""
    out: list[tuple[int | None, float]] = []
    for tok in spec.split():
        name, _, beats = tok.partition(":")
        dur = float(beats) if beats else 1.0
        if name == "R":
            out.append((None, dur))
            continue
        letter = name[0].upper()
        rest = name[1:]
        acc = 0
        if rest.startswith("#"):
            acc, rest = 1, rest[1:]
        elif rest.startswith("b"):
            acc, rest = -1, rest[1:]
        octave = int(rest)
        midi = 12 * (octave + 1) + _SEMITONES[letter] + acc
        out.append((midi, dur))
    return out


@dataclass(frozen=True)
class Song:
    id: str
    title: str
    segment: str  # pop | classical | bollywood | folk
    notes: tuple[tuple[int, float], ...]  # (midi, beats), rests removed
    verified: bool = True


def _song(id_, title, segment, spec, verified=True):
    notes = tuple((m, d) for m, d in parse_notes(spec) if m is not None)
    return Song(id=id_, title=title, segment=segment, notes=notes, verified=verified)


SEED_SONGS: list[Song] = [
    # ---- pop / traditional western (well-known hooks) ----
    _song("twinkle", "Twinkle Twinkle Little Star", "pop",
          "C4:1 C4:1 G4:1 G4:1 A4:1 A4:1 G4:2 F4:1 F4:1 E4:1 E4:1 D4:1 D4:1 C4:2 "
          "G4:1 G4:1 F4:1 F4:1 E4:1 E4:1 D4:2 G4:1 G4:1 F4:1 F4:1 E4:1 E4:1 D4:2 "
          "C4:1 C4:1 G4:1 G4:1 A4:1 A4:1 G4:2 F4:1 F4:1 E4:1 E4:1 D4:1 D4:1 C4:2"),
    _song("happy-birthday", "Happy Birthday", "pop",
          "D4:0.5 D4:0.5 E4:1 D4:1 G4:1 F#4:2 D4:0.5 D4:0.5 E4:1 D4:1 A4:1 G4:2 "
          "D4:0.5 D4:0.5 D5:1 B4:1 G4:1 F#4:1 E4:2 C5:0.5 C5:0.5 B4:1 G4:1 A4:1 G4:2"),
    _song("mary-lamb", "Mary Had a Little Lamb", "pop",
          "E4:1 D4:1 C4:1 D4:1 E4:1 E4:1 E4:2 D4:1 D4:1 D4:2 E4:1 G4:1 G4:2 "
          "E4:1 D4:1 C4:1 D4:1 E4:1 E4:1 E4:1 E4:1 D4:1 D4:1 E4:1 D4:1 C4:2"),
    _song("jingle-bells", "Jingle Bells (chorus)", "pop",
          "E4:1 E4:1 E4:2 E4:1 E4:1 E4:2 E4:1 G4:1 C4:1.5 D4:0.5 E4:4 "
          "F4:1 F4:1 F4:1.5 F4:0.5 F4:1 E4:1 E4:0.5 E4:0.5 E4:1 D4:1 D4:1 E4:1 D4:2 G4:2"),
    _song("amazing-grace", "Amazing Grace", "pop",
          "D4:1 G4:2 B4:0.5 G4:0.5 B4:2 A4:1 G4:2 E4:1 D4:2 D4:1 G4:2 B4:0.5 G4:0.5 B4:2 A4:1 D5:3"),
    _song("greensleeves", "Greensleeves", "folk",
          "A4:1 C5:2 D5:0.5 E5:0.5 F5:1 E5:1 D5:2 B4:1 G4:1 A4:1 B4:1 C5:2 A4:1 "
          "A4:0.5 G#4:0.5 A4:1 B4:1 G#4:2 E4:2"),
    _song("frere-jacques", "Frere Jacques", "pop",
          "C4:1 D4:1 E4:1 C4:1 C4:1 D4:1 E4:1 C4:1 E4:1 F4:1 G4:2 E4:1 F4:1 G4:2 "
          "G4:0.5 A4:0.5 G4:0.5 F4:0.5 E4:1 C4:1 G4:0.5 A4:0.5 G4:0.5 F4:0.5 E4:1 C4:1 "
          "C4:1 G3:1 C4:2 C4:1 G3:1 C4:2"),
    _song("yankee-doodle", "Yankee Doodle", "folk",
          "C4:1 C4:1 D4:1 E4:1 C4:1 E4:1 D4:1 G3:1 C4:1 C4:1 D4:1 E4:1 C4:2 B3:2 "
          "C4:1 C4:1 D4:1 E4:1 F4:1 E4:1 D4:1 B3:1 G3:1 A3:1 B3:1 C4:2 C4:2"),
    _song("old-macdonald", "Old MacDonald", "pop",
          "G4:1 G4:1 G4:1 D4:1 E4:1 E4:1 D4:2 B4:1 B4:1 A4:1 A4:1 G4:2 "
          "D4:1 G4:1 G4:1 G4:1 D4:1 E4:1 E4:1 D4:2 B4:1 B4:1 A4:1 A4:1 G4:2"),
    _song("london-bridge", "London Bridge", "pop",
          "G4:1 A4:1 G4:1 F4:1 E4:1 F4:1 G4:2 D4:1 E4:1 F4:2 E4:1 F4:1 G4:2 "
          "G4:1 A4:1 G4:1 F4:1 E4:1 F4:1 G4:2 D4:1 G4:1 E4:1 C4:2"),
    _song("row-row", "Row Row Row Your Boat", "pop",
          "C4:1.5 C4:0.5 C4:0.5 D4:0.5 E4:2 E4:0.5 D4:0.5 E4:0.5 F4:0.5 G4:2 "
          "C5:0.5 C5:0.5 C5:0.5 G4:0.5 G4:0.5 G4:0.5 E4:0.5 E4:0.5 E4:0.5 C4:0.5 C4:0.5 C4:0.5 "
          "G4:0.5 F4:0.5 E4:0.5 D4:0.5 C4:2"),
    _song("auld-lang-syne", "Auld Lang Syne", "folk",
          "C4:1 F4:1.5 F4:0.5 F4:1 A4:1 G4:1 F4:1 G4:1 A4:1 F4:1.5 F4:0.5 A4:1 G4:2 "
          "C4:1 F4:1.5 F4:0.5 F4:1 A4:1 G4:1 F4:1 D4:1 D4:1 C4:1.5 C4:0.5 F4:2"),
    _song("silent-night", "Silent Night", "pop",
          "G4:1.5 A4:0.5 G4:1 E4:3 G4:1.5 A4:0.5 G4:1 E4:3 D5:2 D5:1 B4:3 "
          "C5:2 C5:1 G4:3 A4:2 A4:1 C5:1.5 B4:0.5 A4:1 G4:1.5 A4:0.5 G4:1 E4:3"),
    _song("deck-the-halls", "Deck the Halls", "pop",
          "G4:1 F4:0.5 E4:0.5 D4:1 E4:1 F4:1 D4:1 B3:1 C4:1 D4:1 E4:1 F4:1 G4:2 G4:2 "
          "G4:1 A4:0.5 B4:0.5 C5:1 D5:1 D5:0.5 C5:0.5 B4:0.5 A4:0.5 B4:1 A4:2"),
    _song("hot-cross-buns", "Hot Cross Buns", "pop",
          "E4:1 D4:1 C4:2 E4:1 D4:1 C4:2 C4:0.5 C4:0.5 C4:0.5 C4:0.5 D4:0.5 D4:0.5 D4:0.5 D4:0.5 E4:1 D4:1 C4:2"),
    _song("when-the-saints", "When the Saints Go Marching In", "folk",
          "C4:1 E4:1 F4:1 G4:2 C4:1 E4:1 F4:1 G4:2 C4:1 E4:1 F4:1 G4:1 E4:1 C4:1 E4:1 D4:2 "
          "E4:1 E4:1 D4:1 C4:1 C4:1 E4:1 G4:1 G4:1 F4:2 E4:1 F4:1 G4:1 E4:1 C4:1 D4:1 C4:2"),
    _song("oh-susanna", "Oh! Susanna", "folk",
          "C4:0.5 D4:0.5 E4:1 G4:1 G4:0.5 A4:0.5 G4:1 E4:1 C4:0.5 D4:0.5 E4:1 E4:0.5 D4:0.5 C4:1.5 "
          "C4:0.5 D4:0.5 E4:1 G4:1 G4:0.5 A4:0.5 G4:1 E4:1 C4:0.5 D4:0.5 E4:1 D4:0.5 D4:0.5 C4:2"),
    _song("scarborough-fair", "Scarborough Fair", "folk",
          "D4:1 D4:1 A4:2 A4:1 E5:1 F5:0.5 E5:0.5 D5:2 D5:1 F5:1 E5:1 D5:1 C5:1 A4:2 "
          "A4:1 D5:1 C5:1 A4:2 G4:1 A4:1 F4:1 E4:1 D4:2"),
    _song("la-cucaracha", "La Cucaracha", "folk",
          "C4:0.5 C4:0.5 C4:0.5 F4:1.5 A4:1.5 C4:0.5 C4:0.5 C4:0.5 F4:1.5 A4:1.5 "
          "F4:0.5 F4:0.5 E4:0.5 E4:0.5 D4:0.5 D4:0.5 C4:1.5"),
    _song("shave-haircut", "Shave and a Haircut", "pop",
          "C4:1 G3:1 G3:0.5 A3:0.5 G3:2 R:1 B3:1 C4:2"),
    # ---- classical themes ----
    _song("ode-to-joy", "Ode to Joy (Beethoven 9)", "classical",
          "E4:1 E4:1 F4:1 G4:1 G4:1 F4:1 E4:1 D4:1 C4:1 C4:1 D4:1 E4:1 E4:1.5 D4:0.5 D4:2 "
          "E4:1 E4:1 F4:1 G4:1 G4:1 F4:1 E4:1 D4:1 C4:1 C4:1 D4:1 E4:1 D4:1.5 C4:0.5 C4:2"),
    _song("fur-elise", "Fur Elise (opening)", "classical",
          "E5:0.5 D#5:0.5 E5:0.5 D#5:0.5 E5:0.5 B4:0.5 D5:0.5 C5:0.5 "
          "A4:1 R:0.5 C4:0.5 E4:0.5 A4:0.5 B4:1 R:0.5 E4:0.5 G#4:0.5 B4:0.5 C5:1"),
    _song("beethoven-5", "Beethoven Symphony No. 5 (opening)", "classical",
          "G4:0.5 G4:0.5 G4:0.5 Eb4:2 F4:0.5 F4:0.5 F4:0.5 D4:2 "
          "G4:0.5 G4:0.5 G4:0.5 Eb4:2 F4:0.5 F4:0.5 F4:0.5 D4:2"),
    _song("canon-in-d", "Canon in D (Pachelbel, first violin)", "classical",
          "F#5:2 E5:2 D5:2 C#5:2 B4:2 A4:2 B4:2 C#5:2"),
    _song("eine-kleine", "Eine kleine Nachtmusik (opening)", "classical",
          "G4:1 D4:0.5 G4:0.5 D4:0.5 G4:0.5 B4:1 D5:2 C5:1 A4:0.5 C5:0.5 A4:0.5 C5:0.5 F#4:1 A4:2"),
    _song("minuet-in-g", "Minuet in G (Petzold)", "classical",
          "D5:1 G4:0.5 A4:0.5 B4:0.5 C5:0.5 D5:1 G4:1 G4:1 E5:1 C5:0.5 D5:0.5 E5:0.5 F#5:0.5 G4:1 G4:1"),
    _song("turkish-march", "Turkish March (Mozart)", "classical",
          "B4:0.5 A4:0.5 G#4:0.5 A4:0.5 C5:1 R:0.5 D5:0.5 C5:0.5 B4:0.5 C5:0.5 E5:1 R:0.5 "
          "F5:0.5 E5:0.5 D#5:0.5 E5:0.5 B4:0.5 A4:0.5 G#4:0.5 A4:0.5"),
    _song("brahms-lullaby", "Brahms' Lullaby", "classical",
          "E4:1 G4:1 G4:2 E4:1 G4:1 G4:2 E4:1 G4:1 C5:1 B4:1 A4:1 G4:1 A4:1 B4:2"),
    _song("habanera", "Habanera (Carmen)", "classical",
          "D5:1.5 C#5:0.5 C5:1 B4:0.5 Bb4:0.5 A4:2 A4:0.5 G#4:0.5 A4:0.5 Bb4:0.5 A4:0.5 G#4:0.5 F4:2"),
    _song("william-tell", "William Tell Overture (finale)", "classical",
          "E4:0.5 G4:0.5 C5:0.5 C5:0.5 C5:0.5 B4:0.5 A4:0.5 G4:0.5 E4:0.5 G4:0.5 A4:0.5 B4:0.5 C5:1 C5:1"),
    _song("blue-danube", "Blue Danube Waltz (opening)", "classical",
          "C4:1 E4:1 G4:1 C5:3 B4:1 G4:2 C5:3 B4:1 G4:2 D5:1 F5:1 A5:1 D6:3"),
    # ---- Bollywood hooks (approximate seed encodings, unverified) ----
    _song("tum-hi-ho", "Tum Hi Ho (Aashiqui 2)", "bollywood",
          "E4:1 G4:1 A4:2 G4:1 E4:1 D4:1 E4:2 E4:1 G4:1 A4:2 B4:1 A4:1 G4:1 A4:2", verified=False),
    _song("kal-ho-naa-ho", "Kal Ho Naa Ho (title)", "bollywood",
          "G4:1 A4:1 B4:2 A4:1 G4:1 E4:1 D4:2 E4:1 G4:1 A4:2 B4:1 A4:1 G4:1 A4:2", verified=False),
    _song("kuch-kuch-hota-hai", "Kuch Kuch Hota Hai (title)", "bollywood",
          "G4:1 A4:1 B4:1 A4:1 G4:2 E4:1 G4:1 A4:1 G4:1 E4:2 D4:1 E4:1 G4:1 E4:1 D4:2", verified=False),
    _song("chaiyya-chaiyya", "Chaiyya Chaiyya (Dil Se)", "bollywood",
          "D4:1 F4:1 G4:1 F4:1 D4:2 D4:1 F4:1 G4:1 A4:1 G4:1 F4:1 G4:2", verified=False),
    _song("pehla-nasha", "Pehla Nasha (Jo Jeeta Wohi Sikandar)", "bollywood",
          "C4:1 E4:1 G4:2 E4:1 A4:1 G4:1 E4:2 D4:1 E4:1 G4:1 E4:1 D4:1 C4:2", verified=False),
    _song("tujhe-dekha-to", "Tujhe Dekha To (DDLJ)", "bollywood",
          "G4:1 A4:1 B4:2 B4:1 A4:1 G4:1 A4:2 G4:1 A4:1 B4:1 D5:1 B4:1 A4:1 G4:2", verified=False),
    _song("jai-ho", "Jai Ho (Slumdog Millionaire)", "bollywood",
          "A4:1 B4:1 C5:2 B4:1 A4:1 G4:1 A4:2 E4:1 G4:1 A4:1 B4:1 A4:1 G4:1 E4:2", verified=False),
    _song("dil-diyan-gallan", "Dil Diyan Gallan (Tiger Zinda Hai)", "bollywood",
          "E4:1 G4:1 A4:1 G4:1 E4:2 D4:1 E4:1 G4:1 E4:1 D4:1 C4:2 D4:1 E4:1 D4:2", verified=False),
    _song("ae-dil-hai-mushkil", "Ae Dil Hai Mushkil (title)", "bollywood",
          "A4:1 G4:1 E4:1 G4:2 A4:1 B4:1 A4:1 G4:1 E4:2 D4:1 E4:1 G4:1 E4:1 D4:2", verified=False),
    _song("gerua", "Gerua (Dilwale)", "bollywood",
          "D4:1 E4:1 G4:2 A4:1 G4:1 E4:1 D4:2 C4:1 D4:1 E4:1 D4:1 C4:1 D4:2", verified=False),
    _song("jana-gana-mana", "Jana Gana Mana (national anthem)", "bollywood",
          "C4:1 C4:1 C4:1 D4:1 E4:2 E4:1 E4:1 F4:1 G4:2 G4:1 A4:1 G4:1 F4:1 E4:1 D4:2", verified=False),
    _song("hum-honge-kamyab", "Hum Honge Kamyab", "bollywood",
          "C4:1 E4:1 G4:2 G4:1 A4:1 G4:1 E4:1 G4:2 E4:1 D4:1 C4:1 D4:1 E4:1 D4:2", verified=False),
]

BY_ID = {s.id: s for s in SEED_SONGS}
