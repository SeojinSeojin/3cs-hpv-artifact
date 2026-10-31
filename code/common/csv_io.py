#!/usr/bin/env python3
"""csv_io.py — CSV reading that survives a round trip through Excel.

Deliberately dependency-free (pandas imported lazily inside the function) so
that every module can import it without creating a cycle: cache_utils already
imports run_hesitancy, so this cannot live there.
"""


def read_csv_any(path, **kw):
    """pd.read_csv, but survive a sheet that came back from Excel.

    An annotator who opens the exemplar worksheet in Excel and saves it gets
    cp1252 (Windows) or mac-roman, not UTF-8 — smart quotes and apostrophes
    become bytes pandas cannot decode, and the run dies on a UnicodeDecodeError
    that names no file the user recognises. Try UTF-8 first so nothing changes
    for well-formed files, then fall back and say which encoding was used.
    """
    import pandas as pd
    last = None
    for enc in ("utf-8", "utf-8-sig", "cp1252", "mac-roman", "latin-1"):
        try:
            d = pd.read_csv(path, encoding=enc, **kw)
            if enc not in ("utf-8", "utf-8-sig"):
                print(f"  NOTE: {path} is not UTF-8; read it as {enc}. "
                      f"Re-save it as UTF-8 to avoid mangled quotes.")
            return d
        except UnicodeDecodeError as e:
            last = e
    raise last
