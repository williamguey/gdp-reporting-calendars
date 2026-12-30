"""Calendar of archived WDI vintages.

(1) Economies with long quarterly GDP: window test repeated on every vintage.
(2) Fiscal reporters: does label-year growth in vintage v line up with the
    current vintage at shift 0, -1 or +1?
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW  # noqa: E402
from gdpio import qnea, vintages, wdi_growth  # noqa: E402
from b02_quarterly_test import window_growth  # noqa: E402

LONGQ = ["AUS", "NZL", "JPN", "ZAF", "SGP", "IND", "THA", "PHL", "BWA", "KEN", "LSO", "JAM"]


def growth(v):
    x = v.pivot(index="year", columns="version", values="value")
    x = x.where(x > 0).reindex(range(x.index.min(), x.index.max() + 1))
    return 100 * np.log(x).diff()


def part1(iso):
    v = vintages(iso)
    if v.empty:
        return []
    gv = growth(v)
    q = qnea(); d = q[(q.iso3 == iso)]
    d = d[d.sa == ("NSA" if (d.sa == "NSA").any() else "SA")]
    s = d.sort_values("t").drop_duplicates("t", keep="last").set_index("t").value
    w = pd.DataFrame({k: window_growth(s, k) for k in range(-4, 4)})
    out = []
    for ver in gv.columns:
        m = w.join(gv[ver].rename("g")).dropna()
        if len(m) < 6:
            continue
        r = np.sqrt((m[list(w.columns)].sub(m.g, axis=0) ** 2).mean()).sort_values()
        out.append((iso, ver, len(m), r.index[0], r.iloc[0], r.index[1], r.iloc[1], np.sqrt(((m[0] - m.g) ** 2).mean())))
    return out


def part2(iso):
    v = vintages(iso)
    if v.empty:
        return []
    gv = growth(v)
    g = wdi_growth(); cur = g[g.iso3 == iso].set_index("year").g
    out = []
    for ver in gv.columns:
        x = gv[ver].dropna()
        x = x[x.index >= x.index.max() - 24]
        sc = {}
        for sh in (-1, 0, 1):
            m = pd.concat([x, cur.shift(-sh).rename("c")], axis=1).dropna()
            sc[sh] = (m.iloc[:, 0].corr(m.c) if len(m) >= 7 and m.iloc[:, 0].std() > 0 else np.nan, len(m))
        cs = {k: a[0] for k, a in sc.items()}
        if all(np.isnan(z) for z in cs.values()):
            continue
        out.append((iso, ver, sc[0][1], cs[-1], cs[0], cs[1], max(cs, key=lambda k: -9 if np.isnan(cs[k]) else cs[k])))
    return out


if __name__ == "__main__":
    qnea()
    fy = "AFG AUS BGD BWA CMR EGY ETH FSM HTI IND IRN MHL MMR MUS NPL NRU NZL PAK PLW PRI SDN SSD SWZ TON TZA UGA WSM".split()
    with ProcessPoolExecutor(8) as ex:
        a = [r for x in ex.map(part1, LONGQ) for r in x]
        b = [r for x in ex.map(part2, fy) for r in x]
    A = pd.DataFrame(a, columns="iso3 version n best rmse second rmse2 rmse_cal".split())
    B = pd.DataFrame(b, columns="iso3 version n c_minus1 c0 c_plus1 best".split())
    A.to_csv(RAW / "derived" / "vintage_window_test.csv", index=False)
    B.to_csv(RAW / "derived" / "vintage_shift_test.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 400)
    for iso, d in A.groupby("iso3"):
        ch = d[(d.best != d.best.shift())]
        print(iso, "vintages", len(d), "| changes in best window:", [(int(r.version), int(r.best), round(r.rmse, 2), round(r.rmse_cal, 2), int(r.n)) for r in ch.itertuples()][:14])
    print()
    for iso, d in B.groupby("iso3"):
        bad = d[d.best != 0]
        print(iso, f"vintages {len(d)} ({d.version.min()}-{d.version.max()}); median corr at 0 = {d.c0.median():.2f}; not best at 0: {len(bad)}",
              [(int(r.version), int(r.best), round(r.c_minus1, 2), round(r.c0, 2), round(r.c_plus1, 2)) for r in bad.itertuples()][:6])
