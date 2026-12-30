"""Randomization of storm histories.

(1) common  : every storm history moves by the same number of years on a ring
              (all distinct shifts), which keeps dependence across economies.
(2) by basin: basins move independently, which keeps dependence within a basin.
Whole-year moves keep the season of each storm, so the share of exposure that
changes label is the same in every draw. Reference distribution: no storm effect.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panelreg import RES, basis, blocks, load, proj, sample  # noqa: E402

RING = (1976, 2022); DRAWS = 1999
L = np.vstack([np.eye(6), [0, 0, 1, 1, 1, 1]]); TERMS = [f"k={k}" for k in range(-2, 4)] + ["sum0to3"]


def stat(A, d, x, Q, y, f, shift=None):
    Xc, Xr, *_ = blocks(A, d, x, shift=shift, ring=RING); out = []
    for X in (Xc, Xr):
        for Z in (X, np.hstack([X * f, X * (1 - f)])):
            P = proj(Z, Q); out.append(L @ np.linalg.lstsq(P, y, rcond=1e-10)[0][:6])
    c, cf, r, rf = out
    return np.array([c, r, c - r, cf, rf, cf - rf])           # statistic x term


if __name__ == "__main__":
    A, O = load(); d = sample(O); Q = basis(d); y = proj(d.g.to_numpy(), Q); f = d.fy.to_numpy(float)[:, None]; n = RING[1] - RING[0] + 1
    b = pd.factorize(np.array(A["basin"]))[0]; rows = []
    for x in sys.argv[1:] or ["P64"]:
        rng = np.random.default_rng(20261223)          # same draws whether indices run together or one by one
        obs = stat(A, d, x, Q, y, f, np.zeros(len(b), int)); assert np.allclose(obs, stat(A, d, x, Q, y, f))
        com = np.array([stat(A, d, x, Q, y, f, np.full(len(b), s)) for s in range(1, n)])
        ind = np.array([stat(A, d, x, Q, y, f, rng.integers(0, n, b.max() + 1)[b]) for _ in range(DRAWS)])
        for i, s in enumerate(["calendar", "reporting", "calendar - reporting", "calendar, fiscal", "reporting, fiscal", "calendar - reporting, fiscal"]):
            for j, t in enumerate(TERMS):
                p = lambda Z: (1 + (np.abs(Z[:, i, j]) >= abs(obs[i, j])).sum()) / (1 + len(Z))
                rows.append(dict(index=x, statistic=s, term=t, b=obs[i, j], p_common=p(com), p_basin=p(ind), sd_basin=ind[:, i, j].std(), q05=np.quantile(ind[:, i, j], .05), q95=np.quantile(ind[:, i, j], .95)))
        R = pd.DataFrame([r for r in rows if r["index"] == x]); R.to_csv(RES / f"randomization_{x}.csv", index=False)
        print(x, "basins", b.max() + 1, "common shifts", len(com), "basin draws", len(ind)); print(R[R.term.isin(["k=0", "k=1", "sum0to3"])].round(3).to_string(index=False))
