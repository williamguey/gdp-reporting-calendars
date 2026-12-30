"""Which window does the same label cover in different databases?

Databases: WDI, UN national accounts main aggregates (UN), IMF World Economic Outlook (WEO),
Penn World Table 11.0 (PWT, real GDP at constant national prices), and the Global Macro
Database series carried in the archive of IMF WP 26/106 (GMD).
(1) window test against quarterly volumes for the four fiscal reporters that have them;
    New Zealand is tested on output- and expenditure-based volumes;
(2) for every fiscal reporter, growth in each database against WDI growth one label
    earlier, at the same label and one label later.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b02_quarterly_test import KS, window_growth  # noqa: E402
from b08_concordance import FISCAL  # noqa: E402
from fetchlib import RAW, ROOT  # noqa: E402
from gdpio import qnea, unama, wdi_growth, weo  # noqa: E402

RES = ROOT / "replication" / "results"


def pwt():
    x = pd.read_excel(RAW / "pwt110" / "pwt110.xlsx", sheet_name="Data", usecols=["countrycode", "year", "rgdpna"]).dropna().sort_values(["countrycode", "year"])
    x["g"] = 100 * x.groupby("countrycode").rgdpna.transform(lambda s: np.log(s).diff()); return x.rename(columns={"countrycode": "iso3"})[["iso3", "year", "g"]].dropna()


def gmd():
    d = pd.read_stata(RAW / "zenodo_20675989" / "rGDP_dta" / "rGDP.dta", convert_categoricals=False).dropna(subset=["gGDP"])
    return pd.DataFrame(dict(iso3=d.iso3, year=d.year.astype(int), g=100 * np.log1p(d.gGDP / 100)))


if __name__ == "__main__":
    DB = {"WDI": wdi_growth(), "UN": unama(), "WEO": weo(), "PWT": pwt(), "GMD": gmd()}; Q = qnea(); S = {}
    for i in ("AUS", "WSM", "IND"):
        z = Q[(Q.iso3 == i) & (Q.sa == "NSA")].sort_values("t").drop_duplicates("t", keep="last"); S[(i, "IMF quarterly")] = z.set_index("t").value
    for x in json.loads((RAW / "dbn_nzl_oecd_qna" / "nzl_oecd_qna.json").read_text(encoding="utf-8-sig"))["series"]["docs"]:
        for c, n in (("Q.N.NZL.S1.S1.B1GQ._Z._Z._Z.XDC.L.N.T0101", "OECD output"), ("Q.N.NZL.S1.S1.B1GQ._Z._Z._Z.XDC.L.N.T0102", "OECD expenditure")):
            if x["series_code"] == c: S[("NZL", n)] = pd.Series([np.nan if a in (None, "NA") else float(a) for a in x["value"]], index=[int(p[:4]) * 4 + int(p[-1]) - 1 for p in x["period"]]).dropna()
    rows = []
    for (i, q), s in S.items():
        for n, G in DB.items():
            w = pd.DataFrame({k: window_growth(s, k) for k in KS}); w["g"] = G[G.iso3 == i].drop_duplicates("year").set_index("year").g; w = w.dropna()
            if len(w) < 6: continue
            r = np.sqrt((w[KS].sub(w.g, axis=0) ** 2).mean()).sort_values(); rows.append(dict(iso3=i, quarterly=q, database=n, n=len(w), first=w.index.min(), last=w.index.max(), best_k=int(r.index[0]), rmse=r.iloc[0], second_k=int(r.index[1]), rmse_second=r.iloc[1], rmse_calendar=r[0]))
    T = pd.DataFrame(rows); T.to_csv(RES / "label_by_database.csv", index=False); pd.set_option("display.width", 220); print(T.round(3).to_string(index=False))
    W = DB["WDI"]; rows = []
    for i in sorted(FISCAL):
        a = W[W.iso3 == i].drop_duplicates("year").set_index("year").g
        for n in ("UN", "WEO", "PWT", "GMD"):
            G = DB[n]; b = G[G.iso3 == i].drop_duplicates("year").set_index("year").g; q = dict(iso3=i, database=n)
            for k in (-1, 0, 1):
                e = pd.concat([b, a.rename(index=lambda y: y - k)], axis=1, join="inner").loc[1990:2019].dropna(); q[f"rmse_{k:+d}"] = float(np.sqrt(((e.iloc[:, 0] - e.iloc[:, 1]) ** 2).mean())) if len(e) >= 8 else np.nan; q["n"] = len(e)
            e = pd.concat([b, a], axis=1, join="inner").loc[1990:2019].dropna(); q["share_equal"] = float(((e.iloc[:, 0] - e.iloc[:, 1]).abs() < .05).mean()) if len(e) else np.nan; rows.append(q)
    B = pd.DataFrame(rows); B.to_csv(RES / "database_against_wdi.csv", index=False)
    print("\nGrowth in each database at label t against WDI growth at label t-1, t, t+1 (RMSE, labels 1990-2019)"); print(B.round(2).to_string(index=False))
