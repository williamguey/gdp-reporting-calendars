"""Quarterly check with windows known by construction.

For storm-exposed economies with quarterly real GDP, annual growth is built from the
same quarters on calendar, June, September and March years (d04). The storms, the economies
and the underlying GDP are the same; only the reporting year changes. Each annual series is
then matched to storms by true window and by the calendar year of its label.
A distributed lag in quarterly growth gives the response at the finer frequency.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panelreg import DATA, RES, fit, read  # noqa: E402

KS = range(-2, 4); Y0, Y1 = 1981, 2019
YEARS = {"calendar": 0, "june": -2, "september": -1, "march": 1}   # quarters from December of the label year


def dummies(*c):
    F = np.hstack([np.eye(len(u))[k] for k, u in (pd.factorize(x) for x in c)]); q, s, _ = np.linalg.svd(F, full_matrices=False); return q[:, s > 1e-9 * s.max()]


def panel(y1=Y1, drop=()):
    """Labels for which all four constructed years exist, economies with at least eight of them."""
    P = read("quarterly_years.csv").dropna(); P = P[P.t.between(Y0, y1) & ~P.iso3.isin(drop)].sort_values(["iso3", "t"])
    return P[P.groupby("iso3").t.transform("size") >= 8].reset_index(drop=True)


def quarters():
    q = read("quarterly_growth.csv"); q["tq"] = 4 * q.year + q.quarter - 1
    return q[q.year.between(Y0, Y1)].sort_values(["iso3", "tq"], ignore_index=True)


def main():
    e = pd.read_csv(DATA / "events_labeled.csv", keep_default_na=False, parse_dates=["date"]); e["tq"] = e.date.dt.year * 4 + e.date.dt.quarter - 1
    E = {x: e.groupby(["iso3", "tq"])[x].sum() for x in ("P64", "D", "P34")}; rows = []; P = panel(); Q = dummies(P.iso3, P.t); cl = P.iso3.to_numpy(str)
    print("annual panel: obs", len(P), "economies", P.iso3.nunique(), " ".join(sorted(P.iso3.unique())))
    for x in E:
        z = lambda i, a, b: sum(E[x].get((i, t), 0.0) for t in range(a, b + 1))
        for name, k in YEARS.items():
            Xr = np.array([[z(i, 4 * (t - j) + k, 4 * (t - j) + 3 + k) for j in KS] for i, t in zip(P.iso3, P.t)]); Xc = np.array([[z(i, 4 * (t - j), 4 * (t - j) + 3) for j in KS] for i, t in zip(P.iso3, P.t)])
            y = P[name].to_numpy(); r, c = fit(y, Xr, Q, cl), fit(y, Xc, Q, cl); G = np.linalg.solve(c["X"].T @ c["X"], c["X"].T @ r["X"]); pred = G @ r["b"]; dif = c["psi"] - r["psi"]
            for j, lag in enumerate(KS):
                rows.append(dict(index=x, reporting_year=name, k=lag, true_window=r["b"][j], se_true=np.sqrt(r["V"][j, j]), calendar_match=c["b"][j], se_calendar=np.sqrt(c["V"][j, j]), predicted_calendar=pred[j], difference=c["b"][j] - r["b"][j],
                                 se_difference=np.sqrt(dif[:, j] @ dif[:, j]), own_year_recorded_here=G[j, 2], n=len(P), economies=r["G"], exposed=int(P.iso3[np.abs(Xr).sum(1) > 0].nunique())))
    R = pd.DataFrame(rows); R.to_csv(RES / "quarterly_constructed_years.csv", index=False); pd.set_option("display.width", 220)
    print(R[R["index"] == "P64"].drop(columns="index").round(2).to_string(index=False)); print(R[(R["index"] != "P64") & R.k.isin([0, 1])].round(2).to_string(index=False))
    # quarterly distributed lag: growth on the previous quarter, economy-by-season and quarter effects
    q = quarters(); F = dummies(q.iso3 + (q.tq % 4).astype(str), q.tq); lags = range(-4, 9); out = []
    for x in E:
        X = np.array([[E[x].get((i, t - j), 0.0) for j in lags] for i, t in zip(q.iso3, q.tq)]); r = fit(q.g.to_numpy(), X, F, q.iso3.to_numpy(str))
        for h in range(-4, 9):                               # level relative to the quarter before the storm
            l = np.array([(1.0 if 0 <= j <= h else 0) if h >= 0 else (-1.0 if h < j < 0 else 0) for j in lags]); out.append(dict(index=x, quarter=h, level=l @ r["b"], se=np.sqrt(l @ r["V"] @ l), n=r["n"], economies=r["G"]))
    T = pd.DataFrame(out); T.to_csv(RES / "quarterly_path.csv", index=False); print(T.pivot(index="quarter", columns="index", values=["level", "se"]).round(2).to_string())


if __name__ == "__main__":
    main()
