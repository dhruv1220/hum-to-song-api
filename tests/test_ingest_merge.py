"""Multi-source catalog merge (ingest.py, 2026-12-31).

Synthetic fixtures only: melodies written with humto.midi.write_midi
into temp corpus trees, merged against a hand-built existing catalog.
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ingest as ingest_mod
from humto.midi import write_midi

# Stepwise, >=12 notes, >=8 collapsed, >=4 distinct pitches: plausible.
MELODY_A = [(60 + d, 1.0) for d in
            (0, 2, 4, 5, 4, 2, 0, -1, 0, 2, 4, 2, 0, 0)]
MELODY_B = [(65 + d, 1.0) for d in
            (0, -2, -4, -2, 0, 2, 4, 2, 0, -2, -4, -5, -4, -4)]
# Same contour as A transposed: exact duplicate in interval space.
MELODY_A_TRANSPOSED = [(p + 7, d) for p, d in MELODY_A]
# A with one note nudged: near-duplicate, not exact.
MELODY_A_NUDGED = list(MELODY_A)
MELODY_A_NUDGED[3] = (MELODY_A[3][0] + 1, 1.0)


def row(rid, title, artist, melody, **extra):
    return {"id": rid, "title": title, "artist": artist,
            "segment": "catalog",
            "notes": [[p, d] for p, d in melody], **extra}


class MergeRowsTest(unittest.TestCase):
    def setUp(self):
        self.existing = [row("a--song-a", "Song A", "Artist A", MELODY_A,
                             source="lakh")]

    def test_new_song_added_with_provenance(self):
        merged, stats = ingest_mod.merge_rows(
            self.existing,
            [row("b--song-b", "Song B", "Artist B", MELODY_B,
                 source="pop909", year=2009)])
        self.assertEqual(stats["merge_added"], 1)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[1]["source"], "pop909")
        self.assertEqual(merged[1]["year"], 2009)

    def test_exact_melody_duplicate_dropped_even_transposed(self):
        merged, stats = ingest_mod.merge_rows(
            self.existing,
            [row("x--other", "Other Title", "Someone", MELODY_A_TRANSPOSED,
                 source="pop909")])
        self.assertEqual(stats["merge_exact_dupes"], 1)
        self.assertEqual(len(merged), 1)

    def test_same_title_near_duplicate_dropped(self):
        merged, stats = ingest_mod.merge_rows(
            self.existing,
            [row("a--song-a-2", "Song A", "Artist A", MELODY_A_NUDGED,
                 source="pop909")])
        self.assertEqual(stats["merge_near_dupes"], 1)
        self.assertEqual(len(merged), 1)

    def test_same_title_different_arrangement_kept(self):
        merged, stats = ingest_mod.merge_rows(
            self.existing,
            [row("a--song-a-live", "Song A", "Artist A", MELODY_B,
                 source="pop909")])
        self.assertEqual(stats["merge_added"], 1)
        self.assertEqual(len(merged), 2)

    def test_id_collision_gets_source_suffix(self):
        merged, stats = ingest_mod.merge_rows(
            self.existing,
            [row("a--song-a", "Different Song", "Artist C", MELODY_B,
                 source="pop909")])
        self.assertEqual(stats["merge_id_collisions"], 1)
        self.assertEqual(merged[1]["id"], "a--song-a--pop909")

    def test_duplicate_within_new_batch_dropped(self):
        new = [row("b--song-b", "Song B", "Artist B", MELODY_B,
                   source="pop909"),
               row("b--song-b-copy", "Song B Copy", "Artist B",
                   MELODY_B, source="pop909")]
        merged, stats = ingest_mod.merge_rows(self.existing, new)
        self.assertEqual(stats["merge_added"], 1)
        self.assertEqual(stats["merge_exact_dupes"], 1)
        self.assertEqual(len(merged), 2)


class CoverageTest(unittest.TestCase):
    def test_counts_by_source_and_decade(self):
        rows = [row("1", "T1", "A", MELODY_A, source="lakh"),
                row("2", "T2", "A", MELODY_B, source="pop909", year=2009),
                row("3", "T3", "A", MELODY_B, source="pop909", year=1995),
                row("4", "T4", "A", MELODY_B)]  # pre-provenance row
        cov = ingest_mod.catalog_coverage(rows)
        self.assertEqual(cov["songs"], 4)
        self.assertEqual(cov["by_source"],
                         {"lakh": 1, "pop909": 2, "unknown": 1})
        self.assertEqual(cov["year_known"], 2)
        self.assertEqual(cov["by_decade"], {"1990s": 1, "2000s": 1})


class IngestMergeEndToEndTest(unittest.TestCase):
    def test_metadata_sidecar_and_merge_into(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = os.path.join(tmp, "corpus")
            os.makedirs(os.path.join(corpus, "001"))
            os.makedirs(os.path.join(corpus, "002"))
            write_midi(os.path.join(corpus, "001", "001.mid"), MELODY_B)
            write_midi(os.path.join(corpus, "002", "002.mid"),
                       MELODY_A_TRANSPOSED)
            meta_path = os.path.join(tmp, "meta.csv")
            with open(meta_path, "w") as f:
                f.write("path,title,artist,year\n")
                f.write("001/001.mid,Modern Song,Modern Artist,2015\n")
                f.write("002/002.mid,Song A,Artist A,\n")
            existing_path = os.path.join(tmp, "catalog.jsonl")
            with open(existing_path, "w") as f:
                f.write(json.dumps(row("a--song-a", "Song A", "Artist A",
                                       MELODY_A, source="lakh")) + "\n")
            out_path = os.path.join(tmp, "merged.jsonl")
            stats = ingest_mod.ingest(
                corpus, out_path, source="pop909",
                metadata=ingest_mod.load_metadata(meta_path),
                merge_into=existing_path)
            # 002 is a transposed copy of the existing song: dropped.
            self.assertEqual(stats["merge_added"], 1)
            self.assertEqual(stats["merge_exact_dupes"], 1)
            with open(out_path) as f:
                rows = [json.loads(line) for line in f]
            self.assertEqual(len(rows), 2)
            added = rows[1]
            self.assertEqual(added["title"], "Modern Song")
            self.assertEqual(added["artist"], "Modern Artist")
            self.assertEqual(added["year"], 2015)
            self.assertEqual(added["source"], "pop909")
            self.assertEqual(stats["coverage"]["by_decade"], {"2010s": 1})
            # Binary sibling written for the merged catalog too.
            self.assertTrue(os.path.exists(
                os.path.join(tmp, "merged.npz")))

    def test_merge_in_place_writes_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = os.path.join(tmp, "corpus")
            os.makedirs(os.path.join(corpus, "Artist B"))
            write_midi(os.path.join(corpus, "Artist B", "Song B.mid"),
                       MELODY_B)
            catalog = os.path.join(tmp, "catalog.jsonl")
            with open(catalog, "w") as f:
                f.write(json.dumps(row("a--song-a", "Song A", "Artist A",
                                       MELODY_A, source="lakh")) + "\n")
            stats = ingest_mod.ingest(corpus, catalog, source="pop909",
                                      merge_into=catalog)
            self.assertEqual(stats["merge_added"], 1)
            with open(catalog + ".bak-merge") as f:
                self.assertEqual(len(f.readlines()), 1)
            with open(catalog) as f:
                self.assertEqual(len(f.readlines()), 2)


if __name__ == "__main__":
    unittest.main()
