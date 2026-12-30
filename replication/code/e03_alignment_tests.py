"""Which year match do the GDP data support?

(a) encompassing: add the reallocation terms (Xr - Xc) to each model
(b) one-parameter level-loss regressor built on true windows against calendar years
(c) growth around moved storms: label year given by the storm date, true window, next window
(d) offset scan: windows of fiscal reporters displaced by -12 to +12 months
"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b08_concordance import FR, window  # noqa: E402
from panelreg import DATA, RES, basis, blocks, fit, load, sample  # noqa: E402

A, O = load(); d = sample(O); Q = basis(d); y = d.g.to_numpy(); cl = d.iso3.to_numpy(str); rows = []
for name, drop in (("all", ()), ("without PRI", ("PRI",))):
    s = sample(O, drop=drop); q = basis(s); yy = s.g.to_numpy(); c = s.iso3.to_numpy(str)
    for x in ("P64", "D", "P34"):
        Xc, Xr, Zc, Zr = blocks(A, s, x); keep = [1, 2, 3]            # reallocation at k = -1, 0, 1
        for base, X in (("calendar", Xc), ("reporting", Xr)):
            r = fit(yy, np.hstack([X, (Xr - Xc)[:, keep]]), q, c); j = slice(6, 9); w = r["b"][j] @ np.linalg.pinv(r["V"][j, j]) @ r["b"][j] / 3
            rows.append(dict(sample=name, index=x, test=f"reallocation terms added to {base} model", stat=w, p=stats.f.sf(w, 3, s.iso3[s.fy].nunique() - 1), b0=r["b"][7], se0=np.sqrt(r["V"][7, 7])))
        for lab, Z in (("calendar only", Zc[:, None]), ("true windows only", Zr[:, None]), ("both", np.column_stack([Zc, Zr]))):
            r = fit(yy, Z, q, c); se = np.sqrt(np.diag(r["V"]))
            rows.append(dict(sample=name, index=x, test="level loss: " + lab, stat=r["rss"], b0=r["b"][0], se0=se[0], b1=r["b"][-1] if Z.shape[1] > 1 else np.nan, se1=se[-1] if Z.shape[1] > 1 else np.nan))
R = pd.DataFrame(rows); R.to_csv(RES / "alignment_tests.csv", index=False); print(R.round(3).to_string(index=False))

# (c) residual growth from economy and year effects only, estimated on observations without P64 exposure at lags 0-2 in either match
Xc, Xr, *_ = blocks(A, d, "P64"); clean = (np.abs(np.hstack([Xc[:, 1:5], Xr[:, 1:5]])).sum(1) < .01)
I = pd.get_dummies(d.iso3).to_numpy(float); T = pd.get_dummies(d.t).to_numpy(float); W = np.hstack([I, T]); b = np.linalg.lstsq(W[clean], y[clean], rcond=None)[0]
d["ab"] = y - W @ b; ab = d.set_index(["iso3", "t"]).ab; g = d.set_index(["iso3", "t"]).g
e = pd.read_csv(RES / "moved_events_P64.csv", keep_default_na=False); e = e[e.P64 >= .05]
for k in (-1, 0, 1, 2):          # position relative to the true window
    e[f"ab{k:+d}"] = [ab.get((i, r + k), np.nan) for i, r in zip(e.iso3, e.rep)]; e[f"g{k:+d}"] = [g.get((i, r + k), np.nan) for i, r in zip(e.iso3, e.rep)]
e.to_csv(RES / "moved_event_growth.csv", index=False); u = e.drop_duplicates(["iso3", "rep"])
print("\nab-1 = label year the calendar match calls the storm year (closed before the storm); ab+0 = true window")
print(e[["iso3", "name", "date", "rep", "P64", "ab-1", "ab+0", "ab+1", "g-1", "g+0", "g+1"]].round(2).to_string(index=False))
print("mean over distinct economy-years", u[["ab-1", "ab+0", "ab+1"]].mean().round(2).to_dict(), "median", u[["ab-1", "ab+0", "ab+1"]].median().round(2).to_dict(), "n", len(u))

# (d) displace the windows of fiscal reporters by m whole months, k = 0..3 plus leads, pooled model
ev = pd.read_csv(DATA / "events_labeled.csv", keep_default_na=False, parse_dates=["date"]); ev = ev[ev.fiscal_reporter]
fy = np.flatnonzero(d.fy); out = []
for x in ("P64", "D"):
    Xc, Xr, *_ = blocks(A, d, x)
    for m in range(-12, 13):
        X = Xr.copy(); X[fy] = 0; pos = {(i, t): n for n, i, t in zip(fy, d.iso3[fy], d.t[fy])}
        for i, date, v in zip(ev.iso3, ev.date, ev[x]):
            z = (date - pd.DateOffset(months=m)).date()                    # window displaced by m = date displaced by -m
            L = next(q for q in (z.year - 1, z.year, z.year + 1) if window(FR[i], q)[0] <= z <= window(FR[i], q)[1])
            for j, k in enumerate(range(-2, 4)):
                n = pos.get((i, L + k))
                if n is not None: X[n, j] += v
        if m == 0: assert np.allclose(X, Xr, atol=1e-7), "scan does not reproduce the reporting match at zero"
        f = d.fy.to_numpy(float)[:, None]; r = fit(y, X, Q, cl); rf = fit(y, np.hstack([X * f, X * (1 - f)]), Q, cl)
        out.append(dict(index=x, months=m, rss=r["rss"], rss_split=rf["rss"], b0=r["b"][2], b1=r["b"][3], b0_fiscal=rf["b"][2], b1_fiscal=rf["b"][3]))
S = pd.DataFrame(out); S.to_csv(RES / "offset_scan.csv", index=False)
print(S[S["index"] == "P64"].round(3).to_string(index=False)); print("best displacement", S.loc[S.groupby("index").rss_split.idxmin(), ["index", "months", "rss_split"]].to_string(index=False))
