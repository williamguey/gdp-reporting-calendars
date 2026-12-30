"""Which twelve-month window reproduces WDI annual growth?

For each economy with quarterly real GDP (IMF QNEA) sum four quarters over
candidate windows, compute log growth, and compare with WDI growth on a common
set of label years.  k is the shift, in quarters, of the window end relative to
December of the label year (k=-2: year to June of the label year; k=+1: year to
March of the following year).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW, ROOT  # noqa: E402
from gdpio import qnea, wdi_growth  # noqa: E402

KS = list(range(-5, 5))


def window_growth(s: pd.Series, k: int) -> pd.Series:
    """s: quarterly level indexed by t=4*year+q-1. Growth of 4-quarter sums ending at Q4+k."""
    full = s.reindex(range(int(s.index.min()), int(s.index.max()) + 1))
    roll = full.rolling(4, min_periods=4).sum()
    years = range(int(s.index.min()) // 4, int(s.index.max()) // 4 + 2)
    lev = pd.Series({y: roll.get(4 * y + 3 + k, np.nan) for y in years})
    return 100 * np.log(lev).diff()


def test_one(s, g, first=None, last=None):
    w = pd.DataFrame({k: window_growth(s, k) for k in KS})
    w["g"] = g
    w = w.dropna()
    if first: w = w.loc[w.index >= first]
    if last: w = w.loc[w.index <= last]
    if len(w) < 8:
        return None
    e = w[KS].sub(w.g, axis=0)
    rmse = np.sqrt((e ** 2).mean())
    o = rmse.sort_values()
    return dict(n=len(w), y0=int(w.index.min()), y1=int(w.index.max()), best=int(o.index[0]), rmse_best=o.iloc[0],
                second=int(o.index[1]), rmse_second=o.iloc[1], rmse_cal=rmse[0], sd_g=w.g.std(),
                **{f"rmse_{k}": rmse[k] for k in KS})


def main():
    q = qnea(); g = wdi_growth()
    out = []
    for (iso, sa), d in q.groupby(["iso3", "sa"]):
        # one series per adjustment type: keep the longest
        key = [c for c in ("REFERENCE_PERIOD_REPORTED", "VINDEX_TYPE", "METHODOLOGY") if c in d]
        s = d.sort_values("t").drop_duplicates("t", keep="last").set_index("t").value
        r = test_one(s, g[g.iso3 == iso].set_index("year").g)
        if r:
            out.append(dict(iso3=iso, sa=sa, **r))
    t = pd.DataFrame(out)
    t.to_csv(RAW / "derived" / "quarterly_test_all.csv", index=False)
    t["pref"] = (t.sa == "NSA").astype(int)
    b = t.sort_values(["iso3", "pref", "n"]).groupby("iso3").tail(1).copy()
    b["ratio"] = b.rmse_best / b.rmse_second
    b = b.drop(columns="pref")
    b.to_csv(RAW / "derived" / "quarterly_test.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    print("economies tested", len(b)); print("best window counts"); print(b.best.value_counts().sort_index().to_string())
    cols = ["iso3", "sa", "n", "y0", "y1", "best", "rmse_best", "second", "rmse_second", "rmse_cal", "sd_g"]
    print(b[b.best != 0][cols].round(3).to_string(index=False))
    meta = pd.read_csv(RAW / "derived" / "calendar_documents.csv")
    fy = meta[(meta.year == 2026) & (meta.basis == "FY")].iso3
    print("FY in current metadata and tested:"); print(b[b.iso3.isin(fy)][cols].round(3).to_string(index=False))
    print("weak calendar matches (best=0 but rmse>0.5):"); print(b[(b.best == 0) & (b.rmse_best > .5)][cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
