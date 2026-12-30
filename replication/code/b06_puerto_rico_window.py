"""Puerto Rico: which window links WDI growth to monthly payroll employment?

Annual growth in twelve-month average employment is computed for windows ending
in every month from June of the label year minus 1 to June of the label year plus 1.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW  # noqa: E402
from gdpio import unama, wdi_growth, weo  # noqa: E402

j = json.loads((RAW / "bls_pr_payroll_dbn" / "SMS72000000000000001.json").read_text(encoding="utf-8"))["series"]["docs"][0]
r = [(int(p[:4]) * 12 + int(p[5:7]) - 1, float(v)) for p, v in zip(j["period"], j["value"]) if v not in (None, "NA")]
s = pd.Series(dict(r)).sort_index(); s = s.reindex(range(s.index.min(), s.index.max() + 1))
print("months", s.notna().sum(), f"{s.index.min() // 12}-{s.index.min() % 12 + 1} to {s.index.max() // 12}-{s.index.max() % 12 + 1}")
avg = s.rolling(12).mean(); G = 100 * np.log(avg).diff(12)
src = {"WDI": wdi_growth(), "UN": unama(), "WEO": weo()}
out = []
for n, g in src.items():
    x = g[(g.iso3 == "PRI")].set_index("year").g
    for (a, b) in ((1992, 2019), (1992, 2004), (2005, 2019), (2005, 2024)):
        for m in range(-12, 13):                     # window end = December of label year + m months
            y = pd.Series({L: G.get(L * 12 + 11 + m, np.nan) for L in range(a, b + 1)})
            z = pd.concat([x, y], axis=1).dropna()
            if len(z) >= 8:
                c = np.polyfit(z.iloc[:, 1], z.iloc[:, 0], 1); e = z.iloc[:, 0] - np.polyval(c, z.iloc[:, 1])
                out.append(dict(source=n, sample=f"{a}-{b}", m=m, n=len(z), r2=1 - e.var() / z.iloc[:, 0].var()))
o = pd.DataFrame(out); o.to_csv(RAW / "derived" / "pri_window_test.csv", index=False)
for (n, sm), d in o.groupby(["source", "sample"]):
    b = d.loc[d.r2.idxmax()]; f = lambda k: float(d[d.m == k].r2.iloc[0])
    print(f"{n} {sm} n={int(b.n)} best end-month shift {int(b.m)} (R2 {b.r2:.2f}); June of label year (-6) {f(-6):.2f}; December (0) {f(0):.2f}; June after (+6) {f(6):.2f}")
