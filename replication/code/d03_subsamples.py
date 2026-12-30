"""Where could the choice of year matter? Transfer matrix by subsample, and what a
permanent level loss would look like in annual regressions. No GDP value is used."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panelreg import DATA, KS, RES, basis, blocks, load, proj, read, sample  # noqa: E402

A, O = load(); D = sample(O)
eco = read("economies.csv").set_index("iso3"); small = set(eco.index[eco.population_2015 < 1.5e6])
inc = D.iso3.map(eco.income).fillna(""); reg = D.region
S = [("All economies", np.ones(len(D), bool)), ("Low and middle income", ~inc.isin(["High income", ""])), ("Population below 1.5 million", D.iso3.isin(small)),
     ("Latin America and Caribbean", reg.str.startswith("Latin")), ("East Asia and Pacific", reg.str.startswith("East Asia")), ("South Asia", reg.str.contains("South Asia"))]
S += [("Pacific, population below 1.5 million", reg.str.startswith("East Asia") & D.iso3.isin(small)), ("Fiscal reporters only", D.fy)]
print("regions", D.groupby("region").iso3.nunique().to_dict()); rows = []; z = KS.index(0)
for name, m in S:
    d = D[np.asarray(m)].reset_index(drop=True); Q = basis(d)
    for x in ("P64", "D", "P34"):
        Xc, Xr, Zc, Zr = blocks(A, d, x); C, R, L = proj(Xc, Q), proj(Xr, Q), proj(-Zr, Q)
        ok = np.linalg.cond(C) < 1e6 and (Xr[:, z] > 0).sum() >= 5
        G = np.linalg.lstsq(C, R, rcond=1e-10)[0]; v = pd.Series(R[:, z] ** 2).groupby(d.fy).sum(); lr, lc = (np.linalg.lstsq(X, L, rcond=1e-10)[0] for X in (R, C))
        rows.append(dict(sample=name, index=x, obs=len(d), economies=d.iso3.nunique(), fiscal_economies=d.iso3[d.fy].nunique(), fiscal_variation=v.get(True, 0) / v.sum(), own_year_at_lag0=G[z, z], own_year_at_lag1=G[z + 1, z],
                         loss_true0=lr[z], loss_true1=lr[z + 1], loss_true2=lr[z + 2], loss_cal0=lc[z], loss_cal1=lc[z + 1], loss_cal2=lc[z + 2], usable=ok))
T = pd.DataFrame(rows); T.to_csv(RES / "transfer_subsamples.csv", index=False); pd.set_option("display.width", 220); print(T.round(3).to_string(index=False))
# the same panel under UN labels: Australia's fiscal years one label earlier (as in the Penn World Table), calendar years for Samoa
a = A["iso"].index("AUS"); U = dict(A, E={x: Z.copy() for x, Z in A["E"].items()}); V = D.copy(); V.loc[V.iso3 == "WSM", "fy"] = False; Q = basis(D); rows = []
for Z in U["E"].values():
    assert Z[a, :, 0].sum() == 0; Z[a] = np.column_stack([Z[a, :, 1], Z[a, :, 2], np.zeros(Z.shape[1])])
for lab, E, d in (("WDI", A, D), ("UN", U, V)):
    for x in ("P64", "D", "P34"):
        Xc, Xr, *_ = blocks(E, d, x); C, R = proj(Xc, Q), proj(Xr, Q); G = np.linalg.solve(C.T @ C, C.T @ R)[:, z]; rows.append(dict(labels=lab, index=x, own_year_at_lead1=G[z - 1], own_year_at_lag0=G[z], own_year_at_lag1=G[z + 1], share_of_variation_australia=(R[d.iso3 == "AUS", z] ** 2).sum() / (R[:, z] ** 2).sum()))
T = pd.DataFrame(rows); T.to_csv(RES / "transfer_un_labels.csv", index=False); print(T.round(4).to_string(index=False))
# share of the year left after the storm, exposure-weighted
e = pd.read_csv(DATA / "events_labeled.csv", keep_default_na=False); e = e[e.cal.between(1980, 2019) & e.iso3.isin(D.iso3.unique())]
for x in ("P64", "D", "P34"):
    w = lambda q, c: np.average(q[c], weights=q[x])
    f = e[e.fiscal_reporter]; c = e[~e.fiscal_reporter]
    print(x, "share of reporting year left: calendar-year economies %.3f | fiscal reporters, true window %.3f, calendar year %.3f" % (w(c, "left_rep"), w(f, "left_rep"), w(f, "left_cal")))
