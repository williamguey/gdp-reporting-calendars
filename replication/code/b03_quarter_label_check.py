"""Are the quarterly feeds themselves labelled by calendar quarter?

The first COVID-19 lockdowns fell in April-June 2020 in nearly every economy.
A feed whose trough in year-on-year growth sits in "2020-Q4" is labelled by
fiscal quarters when the fiscal year starts in July.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW  # noqa: E402
from b02_quarterly_test import KS, window_growth  # noqa: E402
from gdpio import qnea, wdi_growth  # noqa: E402

q = qnea(); rows = []
lab = lambda t: f"{t // 4}Q{t % 4 + 1}"
for iso, d in q.groupby("iso3"):
    d = d[d.sa == ("NSA" if (d.sa == "NSA").any() else "SA")]
    s = d.sort_values("t").drop_duplicates("t", keep="last").set_index("t").value
    s = s.reindex(range(s.index.min(), s.index.max() + 1))
    y = 100 * np.log(s).diff(4)
    w = y.loc[[t for t in range(2019 * 4 + 2, 2021 * 4 + 2) if t in y.index]].dropna()
    if len(w) < 6:
        continue
    t0 = int(w.idxmin())
    rows.append(dict(iso3=iso, trough=lab(t0), growth=round(w.min(), 1), next_low=lab(int(w.drop(t0).idxmin())),
                     next_growth=round(w.drop(t0).min(), 1), path=" ".join(f"{lab(t)[2:]}:{v:.1f}" for t, v in w.items())))
t = pd.DataFrame(rows)
t.to_csv(RAW / "derived" / "quarter_label_check.csv", index=False)
pd.set_option("display.width", 230); pd.set_option("display.max_colwidth", 120); pd.set_option("display.max_rows", 200)
print("economies", len(t)); print(t.trough.value_counts().to_string())
# Pakistan: with fiscal quarters moved to calendar quarters, which window reproduces WDI growth?
d = q[(q.iso3 == "PAK") & (q.sa == "NSA")].sort_values("t").drop_duplicates("t", keep="last"); s = pd.Series(d.value.to_numpy(), index=d.t.to_numpy() - 2); g = wdi_growth()
w = pd.DataFrame({k: window_growth(s, k) for k in KS}).join(g[g.iso3 == "PAK"].set_index("year").g).dropna(); r = np.sqrt((w[KS].sub(w.g, axis=0) ** 2).mean())
pd.DataFrame(dict(k=KS, rmse=r.to_numpy(), n=len(w), first=w.index.min(), last=w.index.max())).to_csv(RAW / "derived" / "pak_window_test.csv", index=False); print("Pakistan labels", w.index.min(), "-", w.index.max(), "n", len(w), "| RMSE by window", r.round(3).to_dict())
print(t[(t.trough != "2020Q2") | t.iso3.isin("AUS IND NZL WSM PAK UGA EGY THA".split())].to_string(index=False))
