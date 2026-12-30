"""Match officially published fiscal-year growth to WDI labels.

For each economy, compare published growth for the fiscal year ending in year E
with WDI growth under label E+s (s=-1,0,1) in every archived vintage.  The
smallest root mean squared gap gives the label shift and closest vintage.
Also: Samoa, regression of WDI growth on calendar-year UN growth at lags 0 and 1.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW, ROOT  # noqa: E402
from gdpio import unama, vintages, wdi_growth, weo  # noqa: E402

o = pd.read_csv(ROOT / "replication" / "data" / "official_growth.csv")
rows = []
for iso, d in o.groupby("iso3"):
    v = vintages(iso); x = v.pivot(index="year", columns="version", values="value")
    x = x.reindex(range(x.index.min(), x.index.max() + 1)); g = 100 * (x / x.shift(1) - 1)
    off = d.set_index("fy_end_year").growth_pct
    for ver in g.columns:
        for s in (-1, 0, 1):
            w = g[ver].reindex(off.index + s); w.index = off.index
            e = (w - off).dropna()
            if len(e) == len(off):
                rows.append((iso, ver, s, len(e), float(np.sqrt((e ** 2).mean())), float(e.abs().max())))
t = pd.DataFrame(rows, columns="iso3 version shift n rmse maxabs".split())
best = t.loc[t.groupby(["iso3", "shift"]).rmse.idxmin()].sort_values(["iso3", "rmse"])
best["fye"] = best.iso3.map(o.groupby("iso3").fye.first())
best.to_csv(RAW / "derived" / "official_match.csv", index=False)
print("best vintage per economy and label shift (label = fiscal end year + shift)"); print(best.round(3).to_string(index=False))

u, w, e = unama(), wdi_growth(), weo()
def half(iso, cal, a, b):
    y = w[w.iso3 == iso].set_index("year").g; c = cal[cal.iso3 == iso].set_index("year").g
    m = pd.concat([y.rename("y"), c.rename("c0"), c.shift(1).rename("c1")], axis=1).loc[a:b].dropna()
    X = np.column_stack([np.ones(len(m)), m.c0, m.c1]); k, *_ = np.linalg.lstsq(X, m.y, rcond=None); r = m.y - X @ k
    return len(m), k[1], k[2], 1 - r.var() / m.y.var(), m.y.corr(m.c0)
print("\nWDI growth on calendar-year growth at t and t-1 (June year: about 0.5/0.5; calendar: 1/0)")
for n, iso, c, a, b in [("AUS vs WEO", "AUS", e, 1981, 2024), ("WSM vs UN", "WSM", u, 2014, 2024), ("WSM vs UN", "WSM", u, 2003, 2013), ("WSM vs UN", "WSM", u, 1995, 2002), ("WSM vs UN", "WSM", u, 1983, 1994),
                        ("WSM vs WEO", "WSM", e, 1985, 2004), ("NZL vs WEO", "NZL", e, 1990, 2024)]:
    print(n, a, b, "n=%d b0=%.2f b1=%.2f R2=%.2f corr0=%.2f" % half(iso, c, a, b))
z = pd.concat([w[w.iso3 == "WSM"].set_index("year").g.rename("WDI"), u[u.iso3 == "WSM"].set_index("year").g.rename("UN"), e[e.iso3 == "WSM"].set_index("year").g.rename("WEO")], axis=1)
v = vintages("WSM"); x = v.pivot(index="year", columns="version", values="value"); x = x.reindex(range(x.index.min(), x.index.max() + 1)); gv = 100 * np.log(x).diff()
print(z.join(gv[[c for c in (199804, 200804, 201212, 201412, 201612, 202012) if c in gv]]).loc[1983:2024].round(1).T.to_string())
