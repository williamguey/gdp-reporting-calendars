"""Robustness of the constructed-year comparison: leave out each exposed economy, end year,
and rotation of storm histories by whole years (season kept)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e05_quarterly as q5  # noqa: E402
from panelreg import DATA, RES, fit, proj, read  # noqa: E402

KS = list(range(-2, 4)); K = -2                     # June year
e = pd.read_csv(DATA / "events_labeled.csv", keep_default_na=False, parse_dates=["date"])
Y0Q = 1974 * 4; NQ = (2028 - 1974) * 4; iso = sorted(read("quarterly_growth.csv").iso3.unique()); at = {c: i for i, c in enumerate(iso)}
e = e[e.iso3.isin(iso)]; tq = e.date.dt.year * 4 + e.date.dt.quarter - 1 - Y0Q; ok = tq.between(0, NQ - 1)
E = np.zeros((len(iso), NQ)); np.add.at(E, (e.iso3[ok].map(at).to_numpy(), tq[ok].to_numpy()), e.P64[ok].to_numpy())
basin = e.groupby("iso3").basin.agg(lambda s: s.value_counts().index[0]).reindex(iso); bi = pd.factorize(basin)[0]


def X(P, E, k):
    i = P.iso3.map(at).to_numpy(); t = P.t.to_numpy(); C = np.concatenate([np.zeros((len(E), 1)), np.cumsum(E, 1)], 1); a = np.stack([4 * (t - j) + k - Y0Q for j in KS], 1)
    return C[i[:, None], a + 4] - C[i[:, None], a]


P = q5.panel(); exposed = sorted(P.iso3[np.abs(X(P, E, K)).sum(1) > 0].unique()); rows = []
for name, y1, drop in [("baseline", 2019, ()), ("labels to 2024", 2024, ())] + [(f"without {i}", 2019, (i,)) for i in exposed]:
    P = q5.panel(y1, drop); Q = q5.dummies(P.iso3, P.t); r, c = (fit(P.june.to_numpy(), X(P, E, k), Q, P.iso3.to_numpy(str)) for k in (K, 0)); d = c["psi"] - r["psi"]
    rows.append(dict(variant=name, n=len(P), economies=P.iso3.nunique(), **{f"{m}_k{j}": v["b"][j + 2] for m, v in (("true", r), ("calendar", c)) for j in (0, 1)}, **{f"se_{m}_k{j}": np.sqrt(v["V"][j + 2, j + 2]) for m, v in (("true", r), ("calendar", c)) for j in (0, 1)},
                     diff_k0=c["b"][2] - r["b"][2], se_diff_k0=np.sqrt(d[:, 2] @ d[:, 2]), diff_k1=c["b"][3] - r["b"][3], se_diff_k1=np.sqrt(d[:, 3] @ d[:, 3])))
R = pd.DataFrame(rows); R.to_csv(RES / "quarterly_robustness.csv", index=False); pd.set_option("display.width", 220); print(R.round(2).to_string(index=False))
P = q5.panel(); Q = q5.dummies(P.iso3, P.t); y = proj(P.june.to_numpy(), Q); rng = np.random.default_rng(7); a, n = (1977 - 1974) * 4, 45 * 4          # ring of storm years 1977-2021


def draw(sh):
    W = np.zeros_like(E); j = np.arange(n)
    for i, s in enumerate(sh): W[i, a + (j + 4 * s) % n] = E[i, a + j]
    r, c = (np.linalg.lstsq(proj(X(P, W, k), Q), y, rcond=1e-10)[0] for k in (K, 0)); return np.r_[r[2:4], c[2:4], c[2:4] - r[2:4]]


o = draw(np.zeros(len(iso), int)); com = np.array([draw(np.full(len(iso), s)) for s in range(1, 45)]); ind = np.array([draw(rng.integers(0, 45, bi.max() + 1)[bi]) for _ in range(1999)])
T = pd.DataFrame(dict(statistic=["true window, lag 0", "true window, lag 1", "calendar match, lag 0", "calendar match, lag 1", "difference, lag 0", "difference, lag 1"], b=o,
                      p_common=[(1 + (np.abs(com[:, j]) >= abs(o[j])).sum()) / 45 for j in range(6)], p_basin=[(1 + (np.abs(ind[:, j]) >= abs(o[j])).sum()) / 2000 for j in range(6)], sd_basin=ind.std(0)))
T.to_csv(RES / "quarterly_randomization.csv", index=False); print("basins", bi.max() + 1); print(T.round(3).to_string(index=False))

# rotation reference for the quarterly path (level relative to the quarter before the storm)
q = q5.quarters(); F = q5.dummies(q.iso3 + (q.tq % 4).astype(str), q.tq); yq = proj(q.g.to_numpy(), F); ii = q.iso3.map(at).to_numpy(); tt = q.tq.to_numpy() - Y0Q; LG = np.arange(-4, 9)


def path(W):
    X1 = np.column_stack([W[ii, tt - j] for j in LG]); b = np.linalg.lstsq(proj(X1, F), yq, rcond=1e-10)[0]; pre = np.array([-b[1:4].sum(), -b[2:4].sum(), -b[3], 0.0]); lev = np.cumsum(b[4:]); return np.r_[lev, lev - pre.mean()]          # base: last quarter; mean of quarters -4 to -1


base = path(E); dr = []
for _ in range(1999):
    s = rng.integers(0, 45, bi.max() + 1)[bi]; W = np.zeros_like(E); j = np.arange(n)
    for i, z in enumerate(s): W[i, a + (j + 4 * z) % n] = E[i, a + j]
    dr.append(path(W))
dr = np.array(dr); path_p = pd.DataFrame(dict(base=["last quarter"] * 9 + ["mean of four quarters"] * 9, quarter=list(range(9)) * 2, level=base, p_basin=(1 + (np.abs(dr) >= np.abs(base)).sum(0)) / 2000, sd_basin=dr.std(0), n=len(q), economies=q.iso3.nunique(), exposed=int((np.abs(E[np.unique(ii)]).sum(1) > 0).sum())))
path_p.to_csv(RES / "quarterly_path_randomization.csv", index=False); print(path_p.round(3).to_string(index=False))
