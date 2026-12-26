"""humto — prototype hum-to-song identification.

Pipeline: audio -> YIN pitch track -> note segmentation -> interval
alignment against a reference melody DB -> ranked candidates.
"""

from .match import Matcher, Match
from .melodies import SEED_SONGS, Song
from .pitch import (Note, extract_notes, extract_notes_from_audio,
                    extract_notes_from_wav)

__all__ = ["Matcher", "Match", "SEED_SONGS", "Song", "Note",
           "extract_notes", "extract_notes_from_wav",
           "extract_notes_from_audio"]
