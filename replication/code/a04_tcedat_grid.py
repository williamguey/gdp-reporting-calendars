"""Acquire gridded TCE-DAT (fixed 2015 exposure) and build the cell table.

Output raw/derived/cells.parquet-like npz: every 0.1 degree cell that TCE-DAT
ever reports as exposed, with economy code and 2015 population.
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW, fetch  # noqa: E402

URL = "https://datapub.gfz-potsdam.de/download/10.5880.PIK.2017.008/Geiger_2017_TCE-DAT_global.zip"


def main():
    p = fetch(URL, "tcedat_grid", "Geiger_2017_TCE-DAT_global.zip", note="TCE-DAT gridded events", timeout=300)
    outer = zipfile.ZipFile(p)
    inner = zipfile.ZipFile(io.BytesIO(outer.read("TCE-DAT_single_events_2015.zip")))
    names = [n for n in inner.namelist() if n.lower().endswith(".csv")]
    print("event files", len(names))
    parts = []
    for n in names:
        with inner.open(n) as f:
            head = f.read(4096).decode("latin-1")
        skip = next(i for i, l in enumerate(head.splitlines()) if l.upper().startswith("ISO"))
        d = pd.read_csv(io.BytesIO(inner.read(n)), skiprows=skip, encoding="latin-1", keep_default_na=False)
        d.columns = [c.strip() for c in d.columns]
        d["sid"] = Path(n).name.split("_")[0]
        parts.append(d)
    g = pd.concat(parts, ignore_index=True)
    for c in g.columns:
        if c not in ("ISO", "sid"):
            g[c] = pd.to_numeric(g[c], errors="coerce")
    print(g.shape, list(g.columns)); print(g.head(3).to_string())
    out = RAW / "derived"; out.mkdir(exist_ok=True)
    g["ISO"] = g["ISO"].astype("category"); g["sid"] = g["sid"].astype("category")
    g.to_pickle(out / "tcedat_grid_2015.pkl")
    key = g.assign(la=(g.LAT * 100).round().astype(int), lo=(g.LON * 100).round().astype(int))
    cells = key.groupby(["la", "lo", "ISO"], observed=True).agg(
        pop=("exposed_pop", "max"), pop_min=("exposed_pop", "min"), assets=("exposed_assets", "max"), n=("sid", "size")).reset_index()
    print("cells", len(cells), "pop spread max", float((cells["pop"] - cells["pop_min"]).abs().max()))
    print("duplicate coordinates", int(cells.duplicated(["la", "lo"]).sum()))
    cells.to_csv(out / "cells_2015.csv", index=False)
    s = cells.groupby("ISO", observed=True).agg(cells=("pop", "size"), pop=("pop", "sum"))
    print(s.loc[[c for c in ["AUS", "BGD", "FSM", "HTI", "IND", "MHL", "MMR", "NPL", "NRU", "PAK", "PLW", "PRI", "TON", "WSM", "IRN", "NZL", "FJI", "VUT", "DMA"] if c in s.index]].round(0).to_string())
    print("economies", len(s))


if __name__ == "__main__":
    main()
