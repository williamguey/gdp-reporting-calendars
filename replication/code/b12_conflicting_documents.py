"""Where documents or data conflict with the period we use: what do the numbers say?

Puerto Rico  The printed WDI editions of 1998, 1999, 2001 and 2002 list calendar-year accounts, the later ones years
             ending in June. Planning Board figures by fiscal year are compared with WDI values at the same and at the
             neighbouring labels: real growth 1991-2016 (GAO-18-387, p. 61, data table for Figure 1) and nominal GDP
             1980-2002 (ECLAC, LC/MEX/L.646, Table 19). The WDI series itself breaks in labels 1990 and 2004-2007,
             so a corrected growth series is written as well: UN to 1990, Planning Board 1991-2015, WDI from 2016.
Mauritius    The editions of 2004 and 2006-2009 list years ending in June, all others calendar years. Growth in each
             archived release is compared with calendar-year growth and with the mean of two adjacent calendar years,
             the growth of a year that ends in June when activity is spread evenly.
Ethiopia     The edition of 1998 lists calendar years. Growth in the release of April 1998 is compared with current growth
             at the same and at the neighbouring labels.

Writes data/pri_growth.csv and, in raw/derived/, pri_label_test.csv, mus_release_test.csv, conflict_facts.json.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW, ROOT  # noqa: E402
from gdpio import unama, vintages, wdi, wdi_growth, weo  # noqa: E402

rmse = lambda e: float(np.sqrt((e ** 2).mean()))
DATA = ROOT / "replication" / "data"; NOW = "current"; F = {}


def releases(iso):
    """Percent growth by label, one column per archived release."""
    x = vintages(iso).pivot(index="year", columns="version", values="value"); x = x.reindex(range(int(x.index.min()), int(x.index.max()) + 1)); return 100 * (x / x.shift(1) - 1)


def percent(f, iso):
    """Percent growth by label from a reader that returns 100 x log points."""
    d = f(); return 100 * np.expm1(d[d.iso3 == iso].set_index("year").g / 100)


def planning_board():
    t = pymupdf.open(RAW / "pr_gao_18_387" / "doc.pdf")[65].get_text(); t = t[t.index("Real GDP Growth"):]; rows, y = {}, None
    for k in re.findall(r"-?\d+\.\d+%|\b(?:19|20)\d\d\b", t):
        if k.endswith("%"): rows.setdefault(y, []).append(float(k[:-1]))
        else: y = int(k)
    g = pd.Series({y: v[1] for y, v in rows.items()}, name="planning_board_pct"); assert list(g.index) == list(range(1991, 2017)) and all(len(v) == 2 for v in rows.values())
    e = (RAW / "pr_eclac_2004" / "text.txt").read_text(encoding="utf-8"); e = e[e.index("PRODUCTO BRUTO TOTAL E INTERNO POR SECTORES, AÑOS FISCALES 1980-2002"):]
    m = re.search(r"Producto interno bruto\s*\n((?:\s*\d{1,2} \d{3},\d\s*\n){7})", e); v = [float(x.replace(" ", "").replace(",", ".")) for x in m[1].strip().splitlines() if x.strip()]
    return g, pd.Series(dict(zip((1980, 1985, 1990, 1995, 2000, 2001, 2002), v)), name="planning_board_nominal_musd")


def puerto_rico():
    g, n = planning_board(); w = wdi("NY.GDP.MKTP.KD.ZG"); w = w[w.iso3 == "PRI"].set_index("year").value; G = releases("PRI"); G = G[[c for c in G if c >= 199704]]
    j = json.loads((RAW / "wdi_pri_nominal" / "PRI_NY.GDP.MKTP.CD.json").read_text(encoding="utf-8-sig"))[1]; u = pd.Series({int(r["date"]): r["value"] / 1e6 for r in j if r["value"]}, name="wdi_nominal_musd")
    T = pd.concat([w.rename("wdi_pct"), percent(unama, "PRI").rename("un_pct"), percent(weo, "PRI").rename("weo_pct"), G[201307].rename("wdi_2013_07_pct"), g, n, u], axis=1).sort_index().loc[1980:2019].rename_axis("fiscal_year")       # the WDI file runs from the latest year back
    T["corrected_pct"] = T.un_pct.where(T.index <= 1990, T.planning_board_pct.where(T.index <= 2015, T.wdi_pct)); assert list(T.index) == list(range(1980, 2020)) and T.corrected_pct.notna().all(); T.round(6).to_csv(DATA / "pri_growth.csv"); print(T.drop(columns=["planning_board_nominal_musd", "wdi_nominal_musd"]).round(2).T.to_string())
    R = []; A = pd.concat([G[[c for c in G if c >= 199804]], w.rename(NOW)], axis=1)
    for ver in A:
        for s in (-1, 0, 1):
            e = pd.Series({y: A[ver].get(y + s, np.nan) - g[y] for y in range(1991, 2004)}).dropna()
            if len(e) >= 3: R.append(("real growth, 1991-2003", ver, s, len(e), rmse(e), e.abs().max()))
    for s in (-1, 0, 1):
        e = pd.Series({y: 100 * (u[y + s] / n[y] - 1) for y in n.index}); R.append(("nominal GDP, percent, 1980-2002", NOW, s, len(e), rmse(e), e.abs().max()))
    R = pd.DataFrame(R, columns=["measure", "release", "label_minus_fiscal_year", "n", "rmse", "largest_gap"]); R.to_csv(RAW / "derived" / "pri_label_test.csv", index=False); print(R[R.release == NOW].round(3).to_string(index=False))
    old, new = G[[c for c in G if c <= 201307]].loc[1990].dropna(), G[[c for c in G if c >= 201804]].loc[1990].dropna()
    F.update(pri_1990_until_2013=[float(old.min()), float(old.max()), len(old)], pri_1990_since_2018=[float(new.min()), float(new.max()), len(new)]); print("growth in label 1990, releases 1997-2013 and since 2018:", F)


def mauritius():
    c = percent(wdi_growth, "MUS"); G = releases("MUS"); R = []
    for ver in G:
        e = pd.concat([G[ver].rename("y"), c.rename("c"), ((c + c.shift(1)) / 2).rename("j")], axis=1).loc[1982:2002].dropna()
        if len(e) >= 10 and ver >= 199409: R.append((ver, len(e), rmse(e.y - e.c), rmse(e.y - e.j)))
    R = pd.DataFrame(R, columns=["release", "n", "rmse_calendar_year", "rmse_year_to_june"]); R["closer_to"] = np.where(R.rmse_year_to_june < R.rmse_calendar_year, "year to June", "calendar year"); R.to_csv(RAW / "derived" / "mus_release_test.csv", index=False)
    k = R.closer_to.ne(R.closer_to.shift()).cumsum(); print("Mauritius"); print(R.groupby(k).agg(first=("release", "min"), last=("release", "max"), releases=("release", "size"), closer_to=("closer_to", "first"), calendar=("rmse_calendar_year", "median"), june=("rmse_year_to_june", "median")).round(2).to_string(index=False))
    for n, f in (("un", unama), ("weo", weo)):
        z = percent(f, "MUS"); F[f"mus_{n}_rmse"] = [rmse((c - z.shift(-s)).loc[1980:2019].dropna()) for s in (-1, 0, 1)]        # label one year earlier, same, later


def ethiopia():
    a, c = releases("ETH")[199804].dropna(), percent(wdi_growth, "ETH"); F["eth_1998_corr"] = [float(a.corr(c.shift(-s))) for s in (-1, 0, 1)]; F["eth_1998_labels"] = [int(a.index.min()), int(a.index.max())]


if __name__ == "__main__":
    puerto_rico(); mauritius(); ethiopia(); (RAW / "derived" / "conflict_facts.json").write_text(json.dumps(F, indent=1), encoding="utf-8"); print({k: np.round(v, 2).tolist() for k, v in F.items()})
