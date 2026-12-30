"""Incidence of label changes and the transfer matrix. No GDP value is used; the
availability of growth observations only defines the sample."""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b08_concordance import W, period, under  # noqa: E402
from panelreg import DATA, KS, RES, basis, blocks, load, proj, sample  # noqa: E402

A, O = load(); d = sample(O); K = list(KS); Q = basis(d)
e = pd.read_csv(DATA / "events_labeled.csv", keep_default_na=False)
key = set(zip(d.iso3, d.t)); cal_regime = set(zip(d.iso3[~d.fy], d.t[~d.fy]))


def scope(e, key):
    """Events whose calendar or reporting label is a sample observation; moved if labels differ there."""
    a = [(i, c) in key for i, c in zip(e.iso3, e.cal)]; b = [(i, r) in key and s for i, r, s in zip(e.iso3, e.rep, e.supported)]
    z = e[np.array(a) | np.array(b)].copy(); reg = np.array([(i, c) in cal_regime for i, c in zip(z.iso3, z.cal)])
    z["moved"] = (z.rep != z.cal) & z.fiscal_reporter & ~reg
    return z


m = scope(e, key); rows = []
for g, z0 in (("all economies", m), ("fiscal reporters", m[m.fiscal_reporter])):
    for x in ("P34", "P64", "D"):
        z = z0[z0[x] > (1e-6 if x == "D" else 0)]; v = z[z.moved]
        rows.append(dict(group=g, index=x, events=len(z), moved=len(v), storms_moved=v.sid.nunique(), economies_moved=v.iso3.nunique(), share_events=len(v) / len(z),
                         share_exposure=v[x].sum() / z[x].sum(), later=int((v.rep > v.cal).sum()), earlier=int((v.rep < v.cal).sum())))
I = pd.DataFrame(rows); I.to_csv(RES / "incidence.csv", index=False)
print("obs", len(d), "economies", d.iso3.nunique(), "| fiscal-year obs", int(d.fy.sum()), "economies", d.iso3[d.fy].nunique()); print(I.round(3).to_string(index=False))
r = []
for i, z in m[m.fiscal_reporter].groupby("iso3"):
    q = dict(iso3=i)
    for x in ("P34", "P64", "D"):
        q |= {f"n_{x}": int((z[x] > 0).sum()), f"n_moved_{x}": int((z.moved & (z[x] > 0)).sum()), f"sum_{x}": z[x].sum(), f"moved_{x}": z[x][z.moved].sum()}
    r.append(q)
c = pd.DataFrame(r).set_index("iso3")
for x in ("P34", "P64", "D"):
    s = c[f"moved_{x}"] / c[f"moved_{x}"].sum(); c[f"share_moved_{x}"] = s
    print(f"{x}: largest share {s.max():.3f} ({s.idxmax()}), effective number of economies {1 / (s ** 2).sum():.2f}")
c.to_csv(RES / "incidence_by_economy.csv"); print(c[["n_P34", "n_moved_P34", "n_P64", "n_moved_P64", "sum_P64", "moved_P64", "share_moved_P64", "share_moved_P34", "share_moved_D"]].round(3).to_string())
mo = m[m.moved & (m.P64 > 0)].sort_values("P64", ascending=False); mo["days_after_close"] = [(dt.date.fromisoformat(x) - period(i, c)[1]).days if r > c else np.nan for i, x, c, r in zip(mo.iso3, mo.date, mo.cal, mo.rep)]
print("days between the close of the GDP year that the calendar match uses and the storm: min %d median %d max %d" % (mo.days_after_close.min(), mo.days_after_close.median(), mo.days_after_close.max())); mo.to_csv(RES / "moved_events_P64.csv", index=False)
print(mo[["iso3", "name", "date", "cal", "rep", "left_rep", "P64", "D"]].head(14).round(3).to_string(index=False))
# month of exposure, and the share of an economy's 34-knot exposure that changes label under the windows of other databases
r = [dict(index=x, group=g, month=k, exposure=v) for x in ("P64", "P34") for g, z in (("fiscal reporters", m[m.fiscal_reporter]), ("calendar-year economies", m[~m.fiscal_reporter])) for k, v in z.groupby(z.date.str[5:7].astype(int))[x].sum().items()]
pd.DataFrame(r).to_csv(RES / "exposure_by_month.csv", index=False); r = []
for i in ("AUS", "NZL", "WSM", "IND"):
    z = e[(e.iso3 == i) & e.cal.between(1980, 2019)]; dates = [dt.date.fromisoformat(q) for q in z.date]
    for w in W:
        if w[0] == i and w[4] and w[2] <= 2016 <= w[3]:
            lab = np.array([under(w, q)[0] for q in dates]); r.append(dict(iso3=i, source=w[1], start=w[4], end=w[5], events=len(z), moved_events=int((lab != z.cal).sum()), share_P34=z.P34[lab != z.cal.to_numpy()].sum() / z.P34.sum(), later=int((lab > z.cal).sum()), earlier=int((lab < z.cal).sum())))
B = pd.DataFrame(r); B.to_csv(RES / "database_moved_share.csv", index=False); print("storms of 1980-2019 whose label differs from the storm year, by database"); print(B.round(3).to_string(index=False))
out = {}
for x in ("P64", "D", "P34"):
    Xc, Xr, Zc, Zr = blocks(A, d, x); f = d.fy.to_numpy(float)[:, None]
    def gamma(C, R):
        C, R = proj(C, Q), proj(R, Q); return np.linalg.solve(C.T @ C, C.T @ R), C, R
    G, C, R = gamma(Xc, Xr); H, *_ = gamma(np.hstack([Xc * f, Xc * (1 - f)]), np.hstack([Xr * f, Xr * (1 - f)])); H = H[:6, :6]
    lev = pd.Series(R[:, 2] ** 2, index=d.iso3).groupby(level=0).sum(); lev /= lev.sum(); fl = lev[sorted(set(d.iso3[d.fy]))].sum()
    for n, M in (("pooled", G), ("fiscal", H)):
        pd.DataFrame(M, index=[f"estimated_{k}" for k in K], columns=[f"true_{k}" for k in K]).to_csv(RES / f"transfer_{n}_{x}.csv")
    out[x] = dict(n=len(d), fiscal_share_of_variation=float(fl), top_economies={k: round(float(v), 4) for k, v in lev.sort_values(ascending=False).head(6).items()},
                  pooled={str(k): round(float(v), 4) for k, v in zip(K, G[:, 2])}, fiscal={str(k): round(float(v), 4) for k, v in zip(K, H[:, 2])}, cum_pooled=float(G[2:, 2].sum()), cum_fiscal=float(H[2:, 2].sum()))
    print(x, json.dumps(out[x]))
json.dump(out, open(RES / "transfer_summary.json", "w"), indent=1)
F = dict(country_events=len(e), storms=e.sid.nunique(), economies_with_events=e.iso3.nunique(), country_events_64kt=int((e.P64 > 0).sum()), first_date=e.date.min(), last_date=e.date.max(), obs=len(d), economies=d.iso3.nunique(), growth_mean=d.g.mean(), growth_sd=d.g.std(),
         fiscal_obs=int(d.fy.sum()), fiscal_economies=d.iso3[d.fy].nunique(), sample_events_34kt=int((m.P34 > 0).sum()), sample_storms_34kt=m.sid.nunique(), days_after_close=[int(mo.days_after_close.min()), float(mo.days_after_close.median()), int(mo.days_after_close.max())])
json.dump(F, open(RES / "sample_facts.json", "w"), indent=1, default=float); print(F)
