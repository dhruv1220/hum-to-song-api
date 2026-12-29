"""Tests for gate_kit.py and benchmark_human preflight (2026-12-29)."""

import csv
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark_human import preflight
from gate_kit import POP_IN_DB, build_slots, find_catalog_song, slug, write_kit
from humto.melodies import SEED_SONGS, Song
from humto.pitch import write_wav
from humto.synth import synthesize_hum


def fake_song(title, artist, n=100):
    notes = tuple((60 + (i * 7) % 12, 1.0) for i in range(n))
    return Song(id=slug(title + artist), title=f"{title} — {artist}",
                segment="catalog", notes=notes, verified=False)


class StubMatcher:
    def __init__(self, songs):
        self.songs = songs


class TestGateKit(unittest.TestCase):
    def stub(self):
        songs = [fake_song(t, a) for t, a in POP_IN_DB]
        songs += [fake_song(f"Deep Cut {i}", "Queen")
                  for i in range(60)]
        return StubMatcher(songs + list(SEED_SONGS))

    def test_slug(self):
        self.assertEqual(slug("Tum Hi Ho!"), "tum-hi-ho")

    def test_find_catalog_song_prefers_exact_and_longest(self):
        songs = [fake_song("Hey Jude.1", "The Beatles", 50),
                 fake_song("Hey Jude", "The Beatles", 80),
                 fake_song("Hey Jude", "The Beatles", 200)]
        got = find_catalog_song(songs, "Hey Jude", "The Beatles")
        self.assertEqual(len(got.notes), 200)
        self.assertIsNone(find_catalog_song(songs, "Perfect", "Ed Sheeran"))

    def test_build_slots_composition(self):
        stub = self.stub()
        slots = build_slots(stub, stub.songs, seed=1, do_self_check=False)
        self.assertEqual(len(slots), 50)
        from collections import Counter
        by = Counter((s["segment"], s["slot"]) for s in slots)
        self.assertEqual(by[("pop", "in_db")], 14)
        self.assertEqual(by[("pop", "coverage_probe")], 6)
        self.assertEqual(by[("bollywood", "placeholder")], 12)
        self.assertEqual(by[("bollywood", "coverage_probe")], 3)
        self.assertEqual(by[("obscure", "in_db")], 15)
        files = [s["file"] for s in slots]
        self.assertEqual(len(set(files)), 50)
        self.assertTrue(all(f.endswith(".m4a") for f in files))

    def test_write_kit(self):
        stub = self.stub()
        slots = build_slots(stub, stub.songs, seed=1, do_self_check=False)
        with tempfile.TemporaryDirectory() as d:
            write_kit(slots, d)
            with open(os.path.join(d, "ground_truth.csv")) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 50)
            self.assertEqual(rows[0]["slot"], "in_db")
            self.assertTrue(os.path.exists(
                os.path.join(d, "RECORDING_CHECKLIST.md")))


class TestPreflight(unittest.TestCase):
    def test_missing_silent_and_good(self):
        with tempfile.TemporaryDirectory() as d:
            write_wav(os.path.join(d, "silent.wav"),
                      np.zeros(16000 * 10, dtype=np.float32), 16000)
            audio, _ = synthesize_hum(SEED_SONGS[0], "good",
                                      np.random.default_rng(0),
                                      excerpt_mode="hook")
            write_wav(os.path.join(d, "good.wav"), audio, 16000)
            truth = [{"file": "missing.m4a"}, {"file": "silent.wav"},
                     {"file": "good.wav"}, {"file": "good.wav"}]
            problems = preflight(d, truth)
            flagged = {p["file"] for p in problems}
            self.assertEqual(flagged, {"missing.m4a", "silent.wav", "good.wav"})
            kinds = " ".join(p["problem"] for p in problems)
            self.assertIn("missing", kinds)
            self.assertIn("silent", kinds)
            self.assertIn("duplicate", kinds)


if __name__ == "__main__":
    unittest.main()
