"""Rotation reference for the tests of one match against the other, which rest on few fiscal-year clusters.
Usage: e09_encompassing_rotation.py P64|D|P34

encompassing_rotation_*.csv : reallocation terms added to either distributed-lag model (three terms, Wald/3).
level_loss_*.csv            : one-parameter model of a permanent loss dated at the storm, built on
                              calendar years or on reporting periods, and both regressors together.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panelreg import RES, basis, blocks, load, proj, sample  # noqa: E402

RING = (1976, 2022); DRAWS = 999


def cov(y, X, st):
    """Least squares with clustered covariance; y and X already projected, rows sorted by economy."""
    A = np.linalg.pinv(X.T @ X); b = A @ (X.T @ y); S = np.add.reduceat(X * (y - X @ b)[:, None], st, axis=0) @ A
    return b, S.T @ S


def wald(y, X, st):
    """Cluster-robust Wald statistic for the last three columns."""
    b, V = cov(y, X, st); return b[6:] @ np.linalg.pinv(V[6:, 6:]) @ b[6:] / 3


if __name__ == "__main__":
    x = sys.argv[1] if len(sys.argv) > 1 else "P64"; A, O = load(); bi = pd.factorize(np.array(A["basin"]))[0]; rng = np.random.default_rng(11); rows = []; loss = []; n = RING[1] - RING[0] + 1
    for name, drop in (("all", ()), ("without PRI", ("PRI",))):
        d = sample(O, drop=drop); Q = basis(d); y = proj(d.g.to_numpy(), Q); c = pd.factorize(d.iso3)[0]; st = np.flatnonzero(np.r_[True, np.diff(c) > 0]); G = len(st); N = len(d)
        adj = lambda k: np.sqrt(G / (G - 1) * (N - 1) / (N - Q.shape[1] - k))            # small-sample factor of panelreg.fit with k regressors

        def both(shift):
            Xc, Xr, Zc, Zr = blocks(A, d, x, shift=shift, ring=RING); D = (Xr - Xc)[:, 1:4]; P = proj(np.column_stack([Xc, Xr, D, Zc, Zr]), Q); Z = P[:, 15:]
            bc, Vc = cov(y, Z[:, :1], st); br, Vr = cov(y, Z[:, 1:], st); bb, Vb = cov(y, Z, st); s = adj(2) * np.sqrt(np.diag(Vb))
            return np.array([wald(y, np.hstack([P[:, :6], P[:, 12:15]]), st), wald(y, np.hstack([P[:, 6:12], P[:, 12:15]]), st), bc[0], br[0], bc[0] - br[0], bb[0] / s[0], bb[1] / s[1]]), (adj(1) * Vc[0, 0] ** .5, adj(1) * Vr[0, 0] ** .5, bb, s)

        o, (sc, sr, bb, sb) = both(np.zeros(len(bi), int)); dr = np.array([both(rng.integers(0, n, bi.max() + 1)[bi])[0] for _ in range(DRAWS)])
        for j, m in enumerate(("calendar", "reporting")):
            rows.append(dict(index=x, sample=name, model=m, wald=o[j], p_rotation=(1 + (dr[:, j] >= o[j]).sum()) / (DRAWS + 1), q95=np.quantile(dr[:, j], .95)))
        for j, (m, b, s) in enumerate((("calendar", o[2], sc), ("reporting", o[3], sr), ("calendar - reporting", o[4], np.nan), ("calendar regressor, both entered", bb[0], sb[0]), ("reporting regressor, both entered", bb[1], sb[1])), start=2):
            loss.append(dict(index=x, sample=name, term=m, b=b, se=s, p_rotation=(1 + (np.abs(dr[:, j]) >= abs(o[j])).sum()) / (DRAWS + 1)))
    T = pd.DataFrame(rows); T.to_csv(RES / f"encompassing_rotation_{x}.csv", index=False); print(T.round(3).to_string(index=False))
    T = pd.DataFrame(loss); T.to_csv(RES / f"level_loss_{x}.csv", index=False); print(T.round(4).to_string(index=False))
