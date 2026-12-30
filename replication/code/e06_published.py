"""Reproduce the h = 0 column of Appendix Table A1 of IMF WP 26/106, then change only the year match.

Growth on lagged growth and five weather indices at lags 0-2, economy and year effects,
standard errors clustered by economy. The calendar match is the study's own annual file;
the reporting-period match replaces the index values of fiscal reporters (d05).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panelreg import RES, fit, read  # noqa: E402

V = ["storm", "flood", "drought", "heat", "cold"]; W = [f"{p}{v}" for p in ("", "L.", "L2.") for v in V]


def twoway(d):
    F = np.hstack([np.eye(d.iso3.nunique())[pd.factorize(d.iso3)[0]], np.eye(d.year.nunique())[pd.factorize(d.year)[0]]]); q, s, _ = np.linalg.svd(F, full_matrices=False); return q[:, s > 1e-9 * s.max()]


def estimate(d, y, X, Q):
    r = fit(y, X, Q, d.iso3.to_numpy(str)); n = r["n"]; K = r["K"]; a = (n - K) / (n - (K - d.iso3.nunique() + 1))        # xtreg, fe does not count economy effects nested in clusters
    r["V"] = r["V"] * a; r["psi"] = r["psi"] * np.sqrt(a); return r


def main():
    PUB = read("published_tableA1.csv"); P = read("published_panel.csv"); P["classification"] = P.classification.fillna(""); R = read("published_redated.csv"); key = pd.MultiIndex.from_frame(P[["iso3", "year"]]); C = P[W].to_numpy(float); N = C.copy()
    at = key.get_indexer(pd.MultiIndex.from_frame(R[["iso3", "year"]])); assert (at >= 0).all(); new = R[W].to_numpy(float); N[at] = np.where(np.isfinite(new), new, C[at]); red = set(R.iso3)
    R.groupby("iso3").year.agg(["min", "max", "size"]).to_csv(RES / "published_redated_coverage.csv"); print("re-dated observations", len(R), "of", len(P), "in", len(red), "economies"); rep, res, tm = [], [], []
    for lab, g, lg in (("missing growth = 99th percentile (as published)", "g_fill", "L.g_fill"), ("missing growth left missing", "g", "L.g")):
        m = P[[g, lg]].notna().all(axis=1).to_numpy(); d = P[m].reset_index(drop=True); X, X2 = (np.column_stack([d[lg].to_numpy(), Z[m]]) for Z in (C, N)); y = d[g].to_numpy(); names = ["L.g"] + W
        for grp in ("All", "EMDE", "AE", "Re-dated economies"):
            s = np.ones(len(d), bool) if grp == "All" else (d.iso3.isin(red) if grp[0] == "R" else d.classification.eq(grp)).to_numpy(); q = d[s].reset_index(drop=True); Q = twoway(q); a, b = (estimate(q, y[s], Z[s], Q) for Z in (X, X2))
            if grp[0] != "R":
                se = np.sqrt(np.diag(a["V"])); z = PUB[PUB["sample"] == grp].set_index("term").loc[names]
                rep += [dict(version=lab, sample=grp, term=t, published=pb, published_se=ps, reproduced=x, reproduced_se=s1, n=a["n"], countries=a["G"], outcome_missing=int(q.g.isna().sum())) for t, pb, ps, x, s1 in zip(names, z.published, z.published_se, a["b"], se)]
                gap = max(np.abs(a["b"] - z.published).max(), np.abs(se - z.published_se).max()); print(f"{lab} | {grp}: observations {a['n']}, economies {a['G']}, missing growth {int(q.g.isna().sum())} | largest gap to the 16 published coefficients and s.e. {gap:.4f}")
                if g == "g_fill": assert gap < .00051, "published table not reproduced"
            if g == "g_fill":                             # share of an own-year storm effect recorded at each lag by the calendar match (no use of the outcome)
                c = slice(1, None); lagg = X[s][:, :1]; q1 = lagg - Q @ (Q.T @ lagg); q1 /= np.linalg.norm(q1); res0 = lambda M: (lambda Z: Z - q1 @ (q1.T @ Z))(M - Q @ (Q.T @ M)); G = np.linalg.lstsq(res0(X[s][:, c]), res0(X2[s][:, c]), rcond=1e-12)[0]
                tm.append(dict(sample=grp, **{t: G[W.index(t), W.index("storm")] for t in ("storm", "L.storm", "L2.storm")}))
            for t in names[1:]:
                j = names.index(t); p = a["psi"][:, j] - b["psi"][:, j]
                res.append(dict(version=lab, sample=grp, term=t, calendar=a["b"][j], se_calendar=np.sqrt(a["V"][j, j]), reporting=b["b"][j], se_reporting=np.sqrt(b["V"][j, j]), difference=a["b"][j] - b["b"][j], se_difference=np.sqrt(p @ p), n=a["n"], countries=a["G"]))
    pd.DataFrame(rep).to_csv(RES / "published_reproduction.csv", index=False); T = pd.DataFrame(tm); T.to_csv(RES / "published_transfer.csv", index=False); T2 = pd.DataFrame(res); T2.to_csv(RES / "published_redated.csv", index=False)
    pd.set_option("display.width", 200); print("\nshare of an own-year storm effect recorded at each lag"); print(T.round(3).to_string(index=False)); print(T2[T2.term.isin(["storm", "L.storm", "L2.storm", "flood", "L.flood"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
