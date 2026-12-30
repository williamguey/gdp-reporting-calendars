"""New Zealand: which twelve months does WDI annual GDP cover?

WDI metadata say calendar year. Unadjusted output-based quarterly volumes (OECD
quarterly national accounts, through the DBnomics mirror) are summed over candidate
windows and compared with WDI growth.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b02_quarterly_test import KS, window_growth  # noqa: E402
from fetchlib import RAW, fetch  # noqa: E402
from gdpio import wdi_growth  # noqa: E402

DIM = json.dumps({"REF_AREA": ["NZL"], "TRANSACTION": ["B1GQ"]}, separators=(",", ":"))
URL = f"https://api.db.nomics.world/v22/series/OECD/DSD_NAMAIN1@DF_QNA?dimensions={DIM}&observations=1&limit=200"
CODE = "Q.N.NZL.S1.S1.B1GQ._Z._Z._Z.XDC.L.N.T0101"          # output approach, chained volume, unadjusted

if __name__ == "__main__":
    f = fetch(URL, "dbn_nzl_oecd_qna", "nzl_oecd_qna.json", note="DBnomics mirror of OECD QNA", quiet=True)
    s = next(x for x in json.loads(f.read_text(encoding="utf-8-sig"))["series"]["docs"] if x["series_code"] == CODE)
    v = pd.Series([np.nan if a in (None, "NA") else float(a) for a in s["value"]], index=[int(p[:4]) * 4 + int(p[-1]) - 1 for p in s["period"]]).dropna()
    g = wdi_growth(); w = pd.DataFrame({k: window_growth(v, k) for k in KS}); w["g"] = g[g.iso3 == "NZL"].set_index("year").g; w = w.dropna()
    r = np.sqrt((w[KS].sub(w.g, axis=0) ** 2).mean()); assert r.idxmin() == 1 and r.min() < .01
    pd.DataFrame(dict(k=KS, rmse=r.to_numpy(), n=len(w), first=w.index.min(), last=w.index.max())).to_csv(RAW / "derived" / "nzl_window_test.csv", index=False)
    print("New Zealand labels", w.index.min(), "-", w.index.max(), "| year to March of the following year RMSE %.4f | calendar %.3f" % (r[1], r[0]))
