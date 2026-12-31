#!/usr/bin/env python3
"""Convert a corpus index spreadsheet (.xlsx) to ingest.py's metadata CSV.

Some corpora ship opaque numbered folders plus an index spreadsheet
(POP909: POP909/<id>/<id>.mid with index.xlsx naming each song).
ingest.py --metadata wants path,title,artist,year keyed by path
relative to the corpus root; this builds that CSV from the sheet.

Stdlib only: an .xlsx is a zip of XML, so shared strings + the first
worksheet are parsed directly (no openpyxl dependency).

Usage:
    python3 metadata_from_xlsx.py index.xlsx --out pop909-metadata.csv \
        --id-col id --title-col name --artist-col artist \
        --path-template "{id}/{id}.mid"
Column names match the sheet's header row (case-insensitive).
--artist-col / --year-col are optional; --path-col names a column
already holding the relative path (then no template is needed).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _shared_strings(zf: zipfile.ZipFile) -> list[str]:
    try:
        root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    return ["".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t"))
            for si in root.findall("m:si", NS)]


def read_xlsx_rows(path: str) -> list[list[str]]:
    """First worksheet as rows of strings (sparse cells become '')."""
    with zipfile.ZipFile(path) as zf:
        shared = _shared_strings(zf)
        sheets = sorted(n for n in zf.namelist()
                        if re.match(r"xl/worksheets/sheet\d+\.xml$", n))
        if not sheets:
            raise ValueError("no worksheet found in xlsx")
        root = ET.fromstring(zf.read(sheets[0]))
    rows: list[list[str]] = []
    for row_el in root.iter(f"{{{NS['m']}}}row"):
        cells: dict[int, str] = {}
        for cell in row_el.findall("m:c", NS):
            ref = cell.get("r", "")
            col = 0
            for ch in ref:
                if ch.isalpha():
                    col = col * 26 + (ord(ch.upper()) - ord("A") + 1)
                else:
                    break
            value_el = cell.find("m:v", NS)
            inline = cell.find("m:is/m:t", NS)
            if cell.get("t") == "s" and value_el is not None:
                value = shared[int(value_el.text)]
            elif inline is not None:
                value = inline.text or ""
            elif value_el is not None:
                value = value_el.text or ""
            else:
                value = ""
            cells[col - 1] = value.strip()
        width = max(cells) + 1 if cells else 0
        rows.append([cells.get(i, "") for i in range(width)])
    return rows


def convert(rows: list[list[str]], *, id_col: str | None,
            path_col: str | None, title_col: str,
            artist_col: str | None, year_col: str | None,
            path_template: str) -> list[dict]:
    if not rows:
        return []
    header = [h.strip().lower() for h in rows[0]]

    def idx(name: str | None) -> int | None:
        if name is None:
            return None
        if name.lower() not in header:
            raise ValueError(
                f"column {name!r} not in sheet header {rows[0]}")
        return header.index(name.lower())

    i_id, i_path, i_title = idx(id_col), idx(path_col), idx(title_col)
    i_artist, i_year = idx(artist_col), idx(year_col)
    if i_path is None and i_id is None:
        raise ValueError("need --path-col or --id-col (+ --path-template)")
    out = []
    for row in rows[1:]:
        def get(i: int | None) -> str:
            return row[i] if i is not None and i < len(row) else ""
        title = get(i_title)
        if not title:
            continue
        if i_path is not None:
            rel = get(i_path)
        else:
            rel = path_template.format(id=get(i_id))
        if not rel:
            continue
        entry = {"path": rel, "title": title, "artist": get(i_artist),
                 "year": ""}
        year = get(i_year)
        # Spreadsheet years often arrive as "2009.0".
        if re.fullmatch(r"\d{4}(\.0+)?", year):
            entry["year"] = year[:4]
        out.append(entry)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--id-col", default=None)
    ap.add_argument("--path-col", default=None)
    ap.add_argument("--title-col", required=True)
    ap.add_argument("--artist-col", default=None)
    ap.add_argument("--year-col", default=None)
    ap.add_argument("--path-template", default="{id}/{id}.mid")
    args = ap.parse_args()
    entries = convert(read_xlsx_rows(args.xlsx), id_col=args.id_col,
                      path_col=args.path_col, title_col=args.title_col,
                      artist_col=args.artist_col, year_col=args.year_col,
                      path_template=args.path_template)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["path", "title", "artist", "year"])
        writer.writeheader()
        writer.writerows(entries)
    print(f"wrote {len(entries)} rows to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
