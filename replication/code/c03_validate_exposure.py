"""Compare own country-event exposure with TCE-DAT (fixed 2015 population), 1980-2015.

Storm identifiers were revised between the IBTrACS release behind TCE-DAT and
v04r01, so events match on economy, basin of year-day genesis (within 5 days).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW  # noqa: E402
from gdpio import wdi  # noqa: E402

D = RAW / "derived"
gen = lambda s: pd.to_datetime(s.str[:7], format="%Y%j")
pop = wdi("SP.POP.TOTL"); pop = pop[pop.year == 2015].set_index("iso3").value
c = D / "tce_events.pkl"
if not c.exists():      # country-event indices from TCE-DAT gridded winds
    g = pd.read_pickle(D / "tcedat_grid_2015.pkl"); g["iso3"] = g.ISO.astype(str); g["sid"] = g.sid.astype(str)
    g = g[g.iso3.isin(pop.index)]
    tot = g.drop_duplicates(["iso3", "LAT", "LON"]).groupby("iso3").exposed_pop.sum()
    w = g.exposed_pop / g.iso3.map(pop.reindex(tot.index).clip(lower=tot))
    v = g.windspeed * .514444; u = np.maximum(v - 25.7, 0) / 49.0
    e = pd.DataFrame(dict(sid=g.sid, iso3=g.iso3, D_t=w * u ** 3 / (1 + u ** 3), P34_t=w, P64_t=w * (g.windspeed >= 64), P96_t=w * (g.windspeed >= 96)))
    e = e.groupby(["sid", "iso3"], as_index=False).sum(); e.to_pickle(c)
t = pd.read_pickle(c); t["g"] = gen(t.sid); t = t[t.g.dt.year >= 1980]
e = pd.read_pickle(D / "events.pkl"); e["g"] = gen(e.sid)
e = e[(e.g.dt.year >= 1980) & (e.g.dt.year <= 2015) & e.iso3.isin(t.iso3.unique())]
m = t.merge(e, on=["sid", "iso3"], suffixes=("", "_e"))
lt = t.merge(m[["sid", "iso3"]], how="left", indicator=True).query("_merge=='left_only'").drop(columns="_merge")
le = e.merge(m[["sid", "iso3"]], how="left", indicator=True).query("_merge=='left_only'").drop(columns="_merge")
x = lt.merge(le, on="iso3", suffixes=("", "_e")); x["dd"] = (x.g - x.g_e).abs().dt.days
x = x[x.dd <= 5].sort_values(["dd"]).drop_duplicates(["sid", "iso3"]).drop_duplicates(["sid_e", "iso3"])
b = pd.concat([m, x], ignore_index=True)
lt = lt.merge(x[["sid", "iso3"]], how="left", indicator=True).query("_merge=='left_only'")
le = le.merge(x[["sid_e", "iso3"]].rename(columns={"sid_e": "sid"}), how="left", indicator=True).query("_merge=='left_only'")
print(f"matched {len(b)} (by id {len(m)}, by date {len(x)}); TCE only {len(lt)}; own only {len(le)}")
(D / "validation_counts.json").write_text(json.dumps(dict(matched=len(b), tce_only=len(lt), own_only=len(le))), encoding="utf-8")
res = []
for k in ("D", "P34", "P64", "P96"):
    q = (b[k] > (1e-4 if k == "D" else .01)) | (b[k + "_t"] > (1e-4 if k == "D" else .01))
    full = pd.concat([b[[k, k + "_t"]], lt[[k + "_t"]], le[[k]]]).fillna(0)
    cy = pd.concat([b.assign(y=b.g.dt.year)[["iso3", "y", k, k + "_t"]], lt.assign(y=lt.g.dt.year)[["iso3", "y", k + "_t"]], le.assign(y=le.g.dt.year)[["iso3", "y", k]]]).fillna(0).groupby(["iso3", "y"]).sum()
    r = dict(index=k, matched_pearson=b[k].corr(b[k + "_t"]), matched_spearman=b[k][q].corr(b[k + "_t"][q], method="spearman"), all_events=full[k].corr(full[k + "_t"]),
             economy_year=cy[k].corr(cy[k + "_t"]), mean_tce=b[k + "_t"].mean(), mean_own=b[k].mean(), share_total_unmatched_tce=lt[k + "_t"].sum() / t[k + "_t"].sum(), share_total_unmatched_own=le[k].sum() / e[k].sum())
    res.append(r)
R = pd.DataFrame(res); R.to_csv(D / "exposure_validation.csv", index=False)
pd.set_option("display.width", 220); print(R.round(3).to_string(index=False))
f = "ATG AUS BGD DMA FJI HTI IND JAM MMR PAK PHL PRI TON VUT WSM BHS BLZ DOM MDG".split()
cy = b[b.iso3.isin(f)].groupby("iso3").apply(lambda z: pd.Series(dict(n=len(z), corr_D=z.D.corr(z.D_t), sum_D=z.D.sum(), sum_Dt=z.D_t.sum())), include_groups=False); print(cy.round(2).T.to_string())
