"""metadata_from_xlsx.py: corpus index spreadsheet -> metadata CSV."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import metadata_from_xlsx as mx

try:
    import openpyxl
except ImportError:  # fixture generation only; converter is stdlib
    openpyxl = None


class ConvertTest(unittest.TestCase):
    ROWS = [["id", "name", "artist", "year"],
            ["001", "Modern Song", "Modern Artist", "2015.0"],
            ["002", "Older Song", "", "1999"],
            ["003", "", "No Title", "2001"]]

    def test_id_template_and_year_normalization(self):
        entries = mx.convert(self.ROWS, id_col="id", path_col=None,
                             title_col="name", artist_col="artist",
                             year_col="year",
                             path_template="{id}/{id}.mid")
        self.assertEqual(entries, [
            {"path": "001/001.mid", "title": "Modern Song",
             "artist": "Modern Artist", "year": "2015"},
            {"path": "002/002.mid", "title": "Older Song",
             "artist": "", "year": "1999"},
        ])  # title-less row skipped

    def test_path_column(self):
        rows = [["file", "title"], ["a/b.mid", "Song"]]
        entries = mx.convert(rows, id_col=None, path_col="file",
                             title_col="title", artist_col=None,
                             year_col=None, path_template="{id}.mid")
        self.assertEqual(entries[0]["path"], "a/b.mid")

    def test_missing_column_raises(self):
        with self.assertRaises(ValueError):
            mx.convert(self.ROWS, id_col="nope", path_col=None,
                       title_col="name", artist_col=None, year_col=None,
                       path_template="{id}.mid")


@unittest.skipUnless(openpyxl, "openpyxl needed to build the fixture")
class ReadXlsxTest(unittest.TestCase):
    def test_round_trip_through_real_xlsx(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "index.xlsx")
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.append(["id", "name", "artist", "year"])
            ws.append(["001", "Modern Song", "Modern Artist", 2015])
            ws.append([2, "Numeric Id Song", None, None])
            wb.save(path)
            rows = mx.read_xlsx_rows(path)
            self.assertEqual(rows[0], ["id", "name", "artist", "year"])
            self.assertEqual(rows[1],
                             ["001", "Modern Song", "Modern Artist", "2015"])
            entries = mx.convert(rows, id_col="id", path_col=None,
                                 title_col="name", artist_col="artist",
                                 year_col="year",
                                 path_template="{id}/{id}.mid")
            self.assertEqual(entries[0]["year"], "2015")
            self.assertEqual(entries[1]["path"], "2/2.mid")


if __name__ == "__main__":
    unittest.main()
