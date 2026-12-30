"""Panel tools: exposure blocks under both matches, projection, clustered inference.

Only files in replication/data are read here, so every estimate can be rerun without
the large source files."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
PKG = Path(__file__).resolve().parents[1]
DATA = PKG / "data"; RES = PKG / "results"; RES.mkdir(exist_ok=True)
KS = tuple(range(-2, 4))          # k < 0: storm k years after the GDP label year
IDX = ("P64", "D", "P34", "P96"); YEARS = np.arange(1973, 2028)


def read(name):
    """Read a data file; NA is a valid code (Namibia), so only empty cells are missing."""
    return pd.read_csv(DATA / name, keep_default_na=False, na_values=[""])


def names():
    """Short economy names by ISO code."""
    return read("economies.csv").set_index("iso3").name.to_dict() | {"FSM": "Micronesia", "MHL": "Marshall Islands", "IRN": "Iran", "PRI": "Puerto Rico"}


def load():
    """Exposure arrays and the economy-year table.

    E[x][economy, storm year, 1 + reporting label - calendar label]; Lr and Lc are the
    same sums weighted by the share of the reporting (calendar) year left after the storm.
    """
    O, m, c = read("obs.csv"), read("events_labeled.csv"), read("economies.csv")
    iso = c.iso3.tolist(); at = {k: i for i, k in enumerate(iso)}; m = m[m.iso3.isin(at) & m.cal.between(YEARS[0], YEARS[-1])]
    a = (m.iso3.map(at).to_numpy(), m.cal.to_numpy() - YEARS[0], (m.rep - m.cal).to_numpy() + 1); A = {k: {} for k in ("E", "Lr", "Lc")}
    for x in IDX:
        for k, w in (("E", 1.0), ("Lr", m.left_rep.to_numpy()), ("Lc", m.left_cal.to_numpy())):
            Z = np.zeros((len(iso), len(YEARS), 3)); np.add.at(Z, a, m[x].to_numpy() * w); A[k][x] = Z
    return dict(iso=iso, years=YEARS, basin=c.basin.tolist(), **A), O


def sample(o, y0=1980, y1=2019, y="g", drop=()):
    d = o[o.ok & o[y].notna() & o.t.between(y0, y1) & ~o.iso3.isin(drop)]
    return d.sort_values(["iso3", "t"], ignore_index=True)


def rotate(Z, shift, ring):
    """Move storm histories by whole years on the ring (first, last); shift by economy."""
    a, b = ring; n = b - a + 1; W = np.zeros_like(Z); y = np.arange(n)
    for i, s in enumerate(shift):
        W[i, a + (y + s) % n] = Z[i, a + y]
    return W


def blocks(A, d, x, ks=KS, shift=None, ring=None):
    """Xc, Xr: exposure at each lag under the calendar-year and reporting-period match.
    Zc, Zr: regressor of a permanent level loss dated at the storm."""
    y0 = A["years"][0]; i = d.iso3.map({c: k for k, c in enumerate(A["iso"])}).to_numpy(); t = d.t.to_numpy() - y0; fy = d.fy.to_numpy()
    E, Lr, Lc = (A[k][x] for k in ("E", "Lr", "Lc"))
    if shift is not None:
        E, Lr, Lc = (rotate(Z, shift, (ring[0] - y0, ring[1] - y0)) for Z in (E, Lr, Lc))
    c = lambda Z, k: Z[i, t - k].sum(1)
    r = lambda Z, k: np.where(fy, Z[i, t - k + 1, 0] + Z[i, t - k, 1] + Z[i, t - k - 1, 2], c(Z, k))
    Xc = np.column_stack([c(E, k) for k in ks]); Xr = np.column_stack([r(E, k) for k in ks])
    Zc = c(Lc, 0) + c(E, 1) - c(Lc, 1)
    Zr = np.where(fy, r(Lr, 0) + r(E, 1) - r(Lr, 1), Zc)
    return Xc, Xr, Zc, Zr


def basis(d, mode="year"):
    """Orthonormal basis of economy effects plus time effects."""
    I = np.eye(d.iso3.nunique())[pd.factorize(d.iso3)[0]]
    n = len(d); r = np.arange(n); y = d.t.to_numpy() - d.t.min() + 1; m = y.max() + 2
    T = np.zeros((n, m))
    if mode == "overlap":
        T[r, y - 1] += d.w_prev; T[r, y] += d.w_same; T[r, y + 1] += d.w_next
    else:
        T[r, y] = 1
        if mode == "group":
            T = np.hstack([T, T * d.fy.to_numpy()[:, None]])
        if mode == "region":
            T = np.eye(d.groupby(["region", "t"]).ngroups)[d.groupby(["region", "t"]).ngroup()]
    q, s, _ = np.linalg.svd(np.hstack([I, T]), full_matrices=False)
    return q[:, s > s.max() * 1e-9]


def proj(M, Q):
    return M - Q @ (Q.T @ M)


def fit(y, X, Q, cl, cl2=None):
    """OLS after projection. psi: small-sample-scaled cluster influence, V = psi'psi."""
    y, X = proj(y, Q), proj(X, Q); A = np.linalg.pinv(X.T @ X); b = A @ (X.T @ y); u = y - X @ b; n = len(y); K = X.shape[1] + Q.shape[1]
    def psi(c):
        code = pd.factorize(c)[0]; G = code.max() + 1; S = np.zeros((G, X.shape[1])); np.add.at(S, code, X * u[:, None])
        return np.sqrt(G / (G - 1) * (n - 1) / (n - K)) * S @ A
    P = psi(cl); out = dict(b=b, psi=P, V=P.T @ P, n=n, G=len(P), rss=float(u @ u), u=u, X=X, y=y, A=A, K=K)
    if cl2 is not None:
        a, c = psi(cl2), psi(np.asarray(cl, str).astype(object) + "|" + np.asarray(cl2, str).astype(object)); W = out["V"] + a.T @ a - c.T @ c
        w, v = np.linalg.eigh((W + W.T) / 2); out["V2"] = v @ np.diag(np.clip(w, 0, None)) @ v.T
    return out


def lin(r, L, V="V"):
    """Estimate and standard error of L b."""
    L = np.atleast_2d(L); return L @ r["b"], np.sqrt(np.diag(L @ r[V] @ L.T))
