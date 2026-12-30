"""Main estimates: growth on storm exposure at leads 2-1 and lags 0-3 under both matches.

Same observations, outcome, events, units, controls and covariance estimator; only the
year given to each storm differs. Pooled coefficients, and coefficients that differ
between fiscal-year and calendar-year observations.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panelreg import KS, RES, basis, blocks, fit, load, proj, sample  # noqa: E402

B = 1999
NAMES = [f"k={k}" for k in KS] + [f"sum0to{j}" for j in range(1, 4)]
LM = np.vstack([np.eye(6)] + [[0, 0] + [1] * (j + 1) + [0] * (3 - j) for j in range(1, 4)])


def wild(y, X, Q, cl, L, seed=1):
    """Restricted wild cluster bootstrap p-value (Webb weights) for L b = 0."""
    y0, Xp = proj(y, Q), proj(X, Q); A = np.linalg.pinv(Xp.T @ Xp); b = A @ Xp.T @ y0; h = A @ L; w = Xp @ h
    code = pd.factorize(cl)[0]; G = code.max() + 1; st = np.flatnonzero(np.r_[True, np.diff(code) > 0]); assert len(st) == G
    t = lambda est, U: est / np.sqrt((np.add.reduceat(w[:, None] * U, st, axis=0) ** 2).sum(0))
    t0 = t(L @ b, (y0 - Xp @ b)[:, None])[0]
    bR = b - h * (L @ b) / (L @ h); uR = y0 - Xp @ bR
    v = np.random.default_rng(seed).choice(np.sqrt([.5, 1, 1.5]), (G, B)) * np.random.default_rng(seed + 1).choice([-1, 1], (G, B))
    Y = proj(uR[:, None] * v[code], Q); bs = A @ (Xp.T @ Y)          # restricted fit drops out of L b*
    ts = t(L @ bs, Y - Xp @ bs); return float((np.abs(ts) >= abs(t0) - 1e-12).mean())


def main():
    A, O = load(); d = sample(O); Q = basis(d); cl, yr, y = d.iso3.to_numpy(str), d.t.to_numpy(), d.g.to_numpy(); f = d.fy.to_numpy(float)[:, None]
    rows, infl = [], {}
    for x in sys.argv[1:] or ("P64",):
        Xc, Xr, *_ = blocks(A, d, x)
        for group in ("pooled", "split"):
            S = {m: (X if group == "pooled" else np.hstack([X * f, X * (1 - f)])) for m, X in (("calendar", Xc), ("reporting", Xr))}
            F = {m: fit(y, X, Q, cl, yr) for m, X in S.items()}
            for gi, gname in enumerate(["pooled"] if group == "pooled" else ["fiscal", "calendar-year"]):
                L = np.zeros((9, F["calendar"]["b"].size)); L[:, 6 * gi:6 * gi + 6] = LM
                ncl = pd.Series(cl)[(np.abs(S["reporting"][:, 6 * gi:6 * gi + 6]).sum(1) > 0)].nunique()
                for m, r in F.items():
                    est = L @ r["b"]; se, se2 = (np.sqrt(np.diag(L @ r[v] @ L.T)) for v in ("V", "V2"))
                    for j, n in enumerate(NAMES):
                        p = wild(y, S[m], Q, cl, L[j]) if n in ("k=0", "k=1", "sum0to3") else np.nan
                        rows.append(dict(index=x, group=gname, match=m, term=n, b=est[j], se=se[j], se_twoway=se2[j], p=2 * stats.t.sf(abs(est[j] / se[j]), r["G"] - 1), p_wild=p, n=r["n"], clusters=r["G"], exposed=ncl))
                c, r = F["calendar"]["X"], F["reporting"]["X"]; pred = L @ (np.linalg.lstsq(c, r, rcond=1e-10)[0] @ F["reporting"]["b"])      # transfer matrix times the reporting-period estimates
                rows += [dict(index=x, group=gname, match="predicted calendar", term=n, b=pred[j], n=len(y), clusters=len(np.unique(cl)), exposed=ncl) for j, n in enumerate(NAMES)]
                dif = L @ (F["calendar"]["b"] - F["reporting"]["b"]); ps = (F["calendar"]["psi"] - F["reporting"]["psi"]) @ L.T; se = np.sqrt((ps ** 2).sum(0))
                for j, n in enumerate(NAMES):
                    rows.append(dict(index=x, group=gname, match="calendar - reporting", term=n, b=dif[j], se=se[j], p=2 * stats.t.sf(abs(dif[j] / se[j]), len(ps) - 1), n=len(y), clusters=len(ps), exposed=ncl))
    R = pd.DataFrame(rows); [z.to_csv(RES / f"main_estimates_{x}.csv", index=False) for x, z in R.groupby("index")]
    pd.set_option("display.width", 200)
    for (x, g), z in R.groupby(["index", "group"], sort=False):
        z = z.assign(c=[f"{b:7.2f}" + ("" if np.isnan(s) else f" ({s:.2f})") + ("" if np.isnan(q) else f" w{q:.2f}") for b, s, q in zip(z.b, z.se, z.p_wild)])
        print(f"\n{x} {g} n={z.n.iloc[0]} exposed economies={z.exposed.iloc[0]}"); print(z.pivot(index="term", columns="match", values="c").reindex(NAMES).to_string())


if __name__ == "__main__":
    main()
