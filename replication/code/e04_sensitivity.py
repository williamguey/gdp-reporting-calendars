"""Sensitivity of the comparison between matches. Usage: e04_sensitivity.py P64|D|P34|P96
Every variant is reported. Variants marked + were added after GDP responses were seen.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panelreg import RES, basis, blocks, fit, load, read, sample  # noqa: E402

A, O = load(); rows = []


def run(name, d, x, ks=tuple(range(-2, 4)), mode="year", y="g", trend=False, wins=False):
    Xc, Xr, *_ = blocks(A, d, x, ks); v = d[y].to_numpy(); f = d.fy.to_numpy(float)[:, None]; Q = basis(d, mode); n = len(ks); z = ks.index(0)
    if wins:
        v = np.clip(v, *np.quantile(v, [.01, .99]))
    if trend:
        T = np.eye(d.iso3.nunique())[pd.factorize(d.iso3)[0]] * (d.t.to_numpy() - d.t.mean())[:, None]; T -= Q @ (Q.T @ T)
        q, s, _ = np.linalg.svd(T, full_matrices=False); Q = np.hstack([Q, q[:, s > 1e-8 * s.max()]])
    for g in ("pooled", "fiscal"):
        S = [X if g == "pooled" else np.hstack([X * f, X * (1 - f)]) for X in (Xc, Xr)]
        c, r = (fit(v, X, Q, d.iso3.to_numpy(str)) for X in S)
        L = np.zeros((3, S[0].shape[1])); L[0, z] = L[1, z + 1] = 1; L[2, z:n] = 1
        for t, l in zip(("k=0", "k=1", "cumulative"), L):
            p = (c["psi"] - r["psi"]) @ l
            rows.append(dict(index=x, variant=name, group=g, term=t, calendar=l @ c["b"], se_calendar=np.sqrt(l @ c["V"] @ l), reporting=l @ r["b"], se_reporting=np.sqrt(l @ r["V"] @ l),
                             difference=l @ (c["b"] - r["b"]), se_difference=np.sqrt(p @ p), n=len(d), economies=d.iso3.nunique()))


def main(x):
    d = sample(O); run("baseline", d, x)
    run("leads 1, lags 0-2", d, x, tuple(range(-1, 3))); run("leads 2, lags 0-5", d, x, tuple(range(-2, 6)))
    run("per capita growth", sample(O, y="gpc"), x, y="gpc"); run("growth winsorized 1/99", d, x, wins=True)
    run("labels 1980-2024", sample(O, y1=2024), x); s = sample(O, y1=2024); run("+ labels 1980-2024 without 2020-2022", s[~s.t.between(2020, 2022)].reset_index(drop=True), x); run("labels 1990-2019", sample(O, y0=1990), x)
    for m, n in (("overlap", "period-overlap year effects"), ("region", "region-by-year effects"), ("group", "separate year effects for fiscal reporters")):
        run(n, d, x, mode=m)
    run("+ economy trends", d, x, trend=True); run("Puerto Rico 2004 dropped", d[~((d.iso3 == "PRI") & (d.t == 2004))].reset_index(drop=True), x)
    # the current WDI series for Puerto Rico breaks in labels 1990 and 2004-2007; UN growth replaces WDI growth where its label covers the same months
    p = read("pri_growth.csv").set_index("fiscal_year").corrected_pct; q = d.copy(); m = q.iso3 == "PRI"; q.loc[m, "g"] = 100 * np.log1p(q.t[m].map(p) / 100); run("+ Puerto Rico corrected", q, x)
    q = d.copy(); m = q.g_un.notna(); q.loc[m, "g"] = q.g_un[m]; run("+ UN growth", q, x)
    Xc, Xr, *_ = blocks(A, d, x); big = pd.Series(Xr[:, 2], index=d.index).nlargest(5).index
    run("five largest exposures dropped", d.drop(big).reset_index(drop=True), x)
    lev = pd.Series(Xr[:, 2] ** 2).groupby(d.iso3).sum().nlargest(8).index
    for i in sorted(set(d.iso3[d.fy]) | set(lev)):
        run(f"without {i}", sample(O, drop=(i,)), x)
    R = pd.DataFrame(rows); R.to_csv(RES / f"sensitivity_{x}.csv", index=False); pd.set_option("display.width", 220)
    for g in ("pooled", "fiscal"):
        z = R[R.group == g].assign(c=lambda q: [f"{a:.2f}|{b:.2f}|{e:+.2f}({s:.2f})" for a, b, e, s in zip(q.calendar, q.reporting, q.difference, q.se_difference)])
        print(x, g, "calendar|reporting|difference(se)"); print(z.pivot(index="variant", columns="term", values="c").reindex(z.variant.unique()).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "P64")
