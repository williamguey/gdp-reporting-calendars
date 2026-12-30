"""Compact inputs for the check with constructed reporting years (needs the IMF quarterly file).

quarterly_years.csv  : growth of four-quarter sums on years ending in December, June and
                       September of the label year and in March of the following year.
quarterly_growth.csv : growth on the previous quarter.
Unadjusted volumes are used where they exist, otherwise seasonally adjusted ones.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b02_quarterly_test import window_growth  # noqa: E402
from gdpio import qnea  # noqa: E402
from panelreg import DATA, read  # noqa: E402

YEARS = {"calendar": 0, "june": -2, "september": -1, "march": 1}      # quarters from December of the label year
BAD = {"LKA", "RUS", "SLV", "THA"}                                    # quarterly series that do not reproduce any annual window closely

if __name__ == "__main__":
    q = qnea(); obs = set(read("obs.csv").iso3); S = {}
    for i, d in q[q.iso3.isin(obs - BAD)].groupby("iso3"):
        c = {sa: z.sort_values("t").drop_duplicates("t", keep="last").set_index("t").value for sa, z in d.groupby("sa")}
        s = c.get("NSA", c.get("SA")); s = s[s > 0]
        S[i] = s.rename(index=lambda t: t - 2) if i == "PAK" else s   # the feed labels Pakistan by fiscal quarter
    A, B = [], []
    for i, s in S.items():
        w = pd.DataFrame({n: window_growth(s, k) for n, k in YEARS.items()}).dropna(how="all"); A.append(w.assign(iso3=i, t=w.index))
        g = 100 * np.log(s.reindex(range(int(s.index.min()), int(s.index.max()) + 1))).diff().dropna(); B.append(pd.DataFrame(dict(iso3=i, year=g.index // 4, quarter=g.index % 4 + 1, g=g.to_numpy())))
    A = pd.concat(A)[["iso3", "t", *YEARS]]; B = pd.concat(B)
    A.round(9).to_csv(DATA / "quarterly_years.csv", index=False); B.round(9).to_csv(DATA / "quarterly_growth.csv", index=False)
    print("economies", len(S), "| constructed years", len(A), "| quarters", len(B))
