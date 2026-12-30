"""Do UN AMA and IMF WEO attach the same label to the same fiscal year as WDI?

(1) window test against quarterly GDP for each source;
(2) for fiscal reporters, correlation of source growth in label t with WDI
    growth in label t+s, s in {-1,0,1}.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW  # noqa: E402
from gdpio import qnea, unama, wdi_growth, weo  # noqa: E402
from b02_quarterly_test import test_one  # noqa: E402

FY = "AFG AUS BGD EGY ETH FSM HTI IND IRN MHL MMR NPL NRU NZL PAK PLW PRI SSD TON UGA WSM".split()
src = {"WDI": wdi_growth(), "UN": unama(), "WEO": weo()}
q = qnea(); rows = []
for iso in sorted(q.iso3.unique()):
    d = q[q.iso3 == iso]; d = d[d.sa == ("NSA" if (d.sa == "NSA").any() else "SA")]
    s = d.sort_values("t").drop_duplicates("t", keep="last").set_index("t").value
    if iso == "PAK":  # this feed uses fiscal quarter labels (Q1 = July-September)
        s.index = s.index - 2
    for n, g in src.items():
        x = g[(g.iso3 == iso) & (g.year <= 2024)].set_index("year").g
        r = test_one(s, x)
        if r is None and iso == "EGY":
            r = None
        if r:
            rows.append(dict(source=n, iso3=iso, **{k: r[k] for k in ("n", "y0", "y1", "best", "rmse_best", "second", "rmse_second", "rmse_cal", "sd_g")}))
A = pd.DataFrame(rows); A.to_csv(RAW / "derived" / "source_window_test.csv", index=False)
W = src["WDI"].set_index(["iso3", "year"]).g; rows = []
for n in ("UN", "WEO"):
    for iso in FY:
        x = src[n]; x = x[(x.iso3 == iso) & (x.year <= 2024)].set_index("year").g
        if iso not in W.index.get_level_values(0) or len(x) < 8: continue
        c = W.loc[iso]; res = {}
        for s in (-1, 0, 1):
            y = c.copy(); y.index = y.index - s        # y at t is WDI label t+s
            m = pd.concat([x, y], axis=1, join="inner").dropna(); m = m[m.index >= 1990]
            res[s] = (m.iloc[:, 0].corr(m.iloc[:, 1]), np.sqrt(((m.iloc[:, 0] - m.iloc[:, 1]) ** 2).mean()), len(m))
        b = max(res, key=lambda k: res[k][0])
        rows.append(dict(source=n, iso3=iso, n=res[0][2], c_m1=res[-1][0], c_0=res[0][0], c_p1=res[1][0], rmse_best=res[b][1], best=b))
B = pd.DataFrame(rows); B.to_csv(RAW / "derived" / "source_shift_test.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 300)
print("window test, economies where any source is not calendar or where sources differ")
p = A.pivot(index="iso3", columns="source", values="best"); r = A.pivot(index="iso3", columns="source", values="rmse_best").round(2); rc = A.pivot(index="iso3", columns="source", values="rmse_cal").round(2)
z = p.join(r, rsuffix="_rmse").join(rc, rsuffix="_cal"); print(z[(p != 0).any(axis=1) & p.notna().any(axis=1)].to_string())
print("tested per source", A.groupby("source").size().to_dict())
print(B.round(2).to_string(index=False))
