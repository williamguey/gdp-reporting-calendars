"""Five-hazard extension of e06: what the choice of year does to each weather index.

Regression of Appendix Table A1 of IMF WP 26/106 (h = 0): growth on lagged growth and storm,
flood, drought, heat and cold at lags 0-2, economy and year effects, standard errors clustered
by economy. The calendar match is the study's annual file. The reporting match replaces its
available windows in the 543 selected rows (d05). All five indices rise with
intensity (the study flips the sign of drought and cold), so a negative coefficient means lower
growth. Differences are calendar minus reporting, with standard errors paired by economy.

Samples   All                 196 economies
          Re-dated economies  every row of the 16 economies with at least one re-dated row
          Re-dated rows       the 543 rows alone

Runs offline from the compact files. Writes
weather_estimates, weather_transfer, weather_coverage, weather_leave_one_out and
weather_extremes in results/.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True                             # leaves no cache in the replication folder
HERE = Path(__file__).resolve().parent
CODE = HERE
sys.path.insert(0, str(CODE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from e06_published import V, W, estimate, twoway  # noqa: E402
from panelreg import DATA, RES, read  # noqa: E402

OUT = RES
VERSION = {"g_fill": "missing growth = 99th percentile (as published)", "g": "missing growth left missing"}
SE = dict(calendar="se_calendar", reporting="se_reporting", difference="se_difference"); KEYS = [k for p in SE.items() for k in p]
P, R = read("published_panel.csv"), read("published_redated.csv")
ISO, YEAR = P.iso3.to_numpy(str), P.year.to_numpy(); LABEL = np.array([f"{i} {t}" for i, t in zip(ISO, YEAR)])
at = pd.MultiIndex.from_frame(P[["iso3", "year"]]).get_indexer(pd.MultiIndex.from_frame(R[["iso3", "year"]]))
assert (at >= 0).all() and len(set(at)) == len(R), "re-dated rows must be distinct rows of the panel"
CAL, new = P[W].to_numpy(float), R[W].to_numpy(float)
REP = CAL.copy(); REP[at] = np.where(np.isfinite(new), new, CAL[at])   # as in e06: a window that runs past 2023 keeps the calendar value
LATE = list(LABEL[at[~np.isfinite(new).all(axis=1)]]); MOVED = np.zeros(len(P), bool); MOVED[at] = True; RED = sorted(set(R.iso3))
SAMPLES = {"All": np.ones(len(P), bool), "Re-dated economies": np.isin(ISO, RED), "Re-dated rows": MOVED}
size = lambda c: np.sqrt((c ** 2).sum(0))


def save(rows, name):
    d = pd.DataFrame(rows); d.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n"); return d


def both(m, y="g_fill", cal=CAL):
    """Both matches on the rows in m: the two fits, paired influence by economy, transfer weights.

    Column v of the weights is what the calendar regression shows, term by term, if growth responds one
    for one to index v of the same reporting year and to nothing else: the reporting-year index regressed
    on all 15 calendar regressors, lagged growth and both fixed effects."""
    d = P[m].reset_index(drop=True); Q = twoway(d); lag = d["L." + y].to_numpy()
    c, r = (estimate(d, d[y].to_numpy(), np.column_stack([lag, Z[m]]), Q) for Z in (cal, REP))
    return d, c, r, (c["psi"] - r["psi"])[:, 1:], np.linalg.lstsq(c["X"], r["X"][:, 1:], rcond=1e-12)[0][1:]


def numbers(res):
    """Calendar, reporting and difference with their standard errors, for the 15 weather terms."""
    _, c, r, p, _ = res; s = lambda f: np.sqrt(np.diag(f["V"]))[1:]
    return dict(zip(KEYS, (c["b"][1:], s(c), r["b"][1:], s(r), (c["b"] - r["b"])[1:], size(p))))


def independent(m, y):
    """The same numbers from explicit dummies and least squares, without the shared panel tools."""
    d = P[m]; g = d[y].to_numpy(); who, names = pd.factorize(d.iso3); N, n = len(names), len(d); b, psi, G = [], [], None
    F = np.column_stack([np.eye(N)[who], pd.get_dummies(d.year).to_numpy(float)[:, 1:], d["L." + y]])
    for Z in (CAL[m], REP[m]):
        X = np.hstack([Z, F]); I = np.linalg.pinv(X); k = np.linalg.matrix_rank(X) - N + 1       # economy effects are not counted, as in xtreg, fe
        e = I[:15] * (g - X @ (I @ g)); b.append(I[:15] @ g); G = I[:15] @ REP[m] if G is None else G
        psi.append(np.sqrt(N / (N - 1) * (n - 1) / (n - k)) * np.stack([e[:, who == i].sum(1) for i in range(N)]))
    return dict(zip(KEYS, (b[0], size(psi[0]), b[1], size(psi[1]), b[0] - b[1], size(psi[0] - psi[1])))), G


def estimates(tag, m, res):
    """The 15 terms, and the difference that the weights alone imply if the reporting estimates are taken as true."""
    d, c, r, p, G = res; q = numbers(res); who = pd.unique(d.iso3); h = (p / size(p)) ** 2              # share of each economy in the variance of a difference
    D = G - np.eye(15); implied, se_implied = D @ q["reporting"], size(r["psi"][:, 1:] @ D.T)
    rest = np.linalg.lstsq(c["X"], r["u"], rcond=1e-12)[0][1:]; assert np.abs(q["difference"] - implied - rest).max() < 1e-8      # what is left is the reporting fit's residual on the calendar regressors
    n = dict(n=len(d), economies=len(who), redated_rows=int(MOVED[m].sum()), filled_rows=int(P.loc[m, ["g", "L.g"]].isna().any(axis=1).sum()))
    return [dict(**tag, index=V[j % 5], lag=j // 5, term=t, **{k: q[k][j] for k in KEYS}, implied_difference=implied[j], se_implied=se_implied[j], **n,
                 effective_economies=1 / (h[:, j] ** 2).sum(), top_economy=who[h[:, j].argmax()], top_share=h[:, j].max(), redated_economies_share=h[np.isin(who, RED), j].sum()) for j, t in enumerate(W)]


def transfer(tag, res):
    """Weights for a same-year-only response to each index: own index at lags 0-2, the largest other loading, all 15 terms."""
    d, c, r, _, G = res; sc, sr = size(c["X"][:, 1:]), size(r["X"][:, 1:]); out = []
    for j, v in enumerate(V):
        own = G[[j, j + 5, j + 10], j]; other = np.where(np.arange(15) % 5 == j, 0, G[:, j] * sc / sr[j]); k = np.abs(other).argmax()
        out.append(dict(**tag, response=v, own_lag0=own[0], own_lag1=own[1], own_lag2=own[2], own_sum=own.sum(), largest_other_term=W[k], largest_other_weight=G[k, j], largest_other_weight_sd=other[k], **dict(zip(W, G[:, j])), n=len(d), economies=d.iso3.nunique()))
    return out


def coverage(s, m, res):
    """Support of each lag-0 index, and the share of rows and economies in the variation that identifies its coefficient."""
    d, c, r, _, _ = res; lab = LABEL[m]; changed = np.abs(CAL[m] - REP[m]) > .01 * np.maximum(CAL[m], REP[m]); out = []
    for match, f, Z in (("calendar", c, CAL[m]), ("reporting", r, REP[m])):
        E = (f["X"] @ f["A"] / np.diag(f["A"]))[:, 1:6]; H = (E / size(E)) ** 2                           # index net of all other regressors and fixed effects
        for j, v in enumerate(V):
            x, e, k = Z[:, j], pd.Series(H[:, j]).groupby(d.iso3).sum(), changed[:, j]
            out.append(dict(sample=s, match=match, index=v, rows=len(d), economies=d.iso3.nunique(), nonzero_rows=int((x > 0).sum()), nonzero_economies=d.iso3[x > 0].nunique(), changed_rows=int(k.sum()), changed_economies=d.iso3[k].nunique(), largest_value=x.max(), largest_row=lab[x.argmax()],
                            top_row=lab[H[:, j].argmax()], top_row_share=H[:, j].max(), top_economy=e.idxmax(), top_economy_share=e.max(), redated_rows_share=H[MOVED[m], j].sum()))
    return out


def leave_out():
    """One economy left out at a time, and single rows: those that dominate flood, and those with a window past 2023."""
    runs = [(s, "none", "none", np.zeros(len(P), bool)) for s in SAMPLES] + [(s, "economy", i, ISO == i) for s in list(SAMPLES)[1:] for i in RED]
    runs += [(s, "rows", " + ".join(k), np.isin(LABEL, k)) for s, k in [("All", ["MLI 1992"]), ("All", ["MLI 1992", "SEN 1979"]), ("Re-dated economies", ["EGY 2019"]), ("Re-dated economies", LATE), ("Re-dated rows", LATE)]]; rows, ext = [], []
    for s, unit, lab, x in runs:
        assert unit == "none" or (SAMPLES[s] & x).any(); res = both(SAMPLES[s] & ~x); q, G = numbers(res), res[4]
        rows += [dict(sample=s, dropped_unit=unit, dropped=lab, index=v, **{f"weight_lag{k}": G[j + 5 * k, j] for k in range(3)}, **{k: q[k][j] for k in KEYS}, n=res[1]["n"], economies=res[1]["G"]) for j, v in enumerate(V)]
    L = save(rows, "weather_leave_one_out")
    for (s, v), z in L[L.dropped_unit == "economy"].groupby(["sample", "index"], sort=False):
        b = L[(L["sample"] == s) & (L["index"] == v) & (L.dropped_unit == "none")].iloc[0]; z = z.set_index("dropped"); assert list(z.index) == RED
        for k in ["weight_lag0", "weight_lag1", "weight_lag2", *SE]:
            u = z[k]; jack = np.sqrt((len(u) - 1) / len(u) * ((u - b[k]) ** 2).sum()) if k in SE else np.nan       # delete-one-economy jackknife
            ext.append(dict(sample=s, index=v, quantity=k, full=b[k], min=u.min(), min_without=u.idxmin(), max=u.max(), max_without=u.idxmax(), without_PRI=u["PRI"], sign_changes=int((u * b[k] < 0).sum()), se=b[SE[k]] if k in SE else np.nan, se_jackknife=jack))
    return L, save(ext, "weather_extremes")


def verify(E, T, gap):
    """Independent re-estimation, the stored results of e06, and reconstruction error in the calendar values."""
    assert gap < 1e-7, f"independent estimates differ by {gap:.1e}"; print(f"independent re-estimation of every estimate, error and weight: largest gap {gap:.1e}")
    z = E.merge(pd.read_csv(RES / "published_redated.csv"), on=["version", "sample", "term"], suffixes=("", "_old")); a = max((z[k] - z[k + "_old"]).abs().max() for k in KEYS); lags = ["storm", "L.storm", "L2.storm"]
    w = pd.read_csv(RES / "published_transfer.csv").set_index("sample")[lags]; t = T[(T.version == VERSION["g_fill"]) & (T.response == "storm") & T["sample"].isin(w.index)].set_index("sample")[lags]; b = (t - w.loc[t.index]).abs().max().max()
    assert len(z) == 60 and (z.n == z.n_old).all() and (z.economies == z.countries).all() and len(t) == 2 and max(a, b) < 1e-7, (len(z), a, b)
    print(f"published_redated.csv: {len(z)} terms, largest gap {a:.1e}; storm weights in published_transfer.csv: largest gap {b:.1e}"); f = DATA / "weather_rebuilt.csv"
    assert f.exists(), "Stage 3 or the compact archive supplies weather_rebuilt.csv"
    B = pd.read_csv(f, keep_default_na=False, na_values=[""]); assert (B[["iso3", "year"]].to_numpy() == R[["iso3", "year"]].to_numpy()).all(); Z = CAL.copy(); Z[at] = B[W]
    b = max(np.abs(numbers(both(SAMPLES[s], cal=Z))["difference"] - numbers(both(SAMPLES[s]))["difference"]).max() for s in list(SAMPLES)[1:]); assert b < 1e-6 and np.abs(Z - CAL).max() < 1e-7
    print(f"calendar values rebuilt from daily data: largest gap to the study's {np.abs(Z - CAL).max():.1e}, largest change in any difference {b:.1e}")


def main():
    n = P.groupby("iso3").size(); short = YEAR.max() - YEAR.min() + 1 - n; assert CAL.min() >= 0 and REP.min() >= 0; est, tra, cov, gap = [], [], [], 0.0
    print(f"panel {len(P)} rows, {len(n)} economies, {YEAR.min()}-{YEAR.max()}, absent rows {short[short > 0].to_dict()}; re-dated {len(R)} rows in {len(RED)} economies; calendar value kept at lag 0: {', '.join(LATE)}")
    for s, m0 in SAMPLES.items():
        for y, ver in VERSION.items():
            m = m0 & P[[y, "L." + y]].notna().all(axis=1).to_numpy(); res = both(m, y); q, (q1, G1), tag = numbers(res), independent(m, y), dict(version=ver, sample=s)
            gap = max([gap, np.abs(res[4] - G1).max()] + [np.abs(q[k] - q1[k]).max() for k in KEYS]); est += estimates(tag, m, res); tra += transfer(tag, res); cov += coverage(s, m, res) if y == "g_fill" else []
    E, T, C = save(est, "weather_estimates"), save(tra, "weather_transfer"), save(cov, "weather_coverage"); verify(E, T, gap); L, X = leave_out()
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); show = lambda t, d: print(f"\n{t}\n" + d.round(3).to_string(index=False)); pub = lambda d: d[d.version == VERSION["g_fill"]]
    show("lag 0, published treatment of missing growth, with own transfer weights", pub(E)[pub(E).lag == 0][["sample", "index", *KEYS, "implied_difference", "effective_economies"]].merge(pub(T).rename(columns={"response": "index"})[["sample", "index", "own_lag0", "own_lag1", "own_lag2"]]))
    show("one economy left out", X[X.quantity.isin(["weight_lag0", "difference"])]); show("flood, rows left out", L[(L.dropped_unit != "economy") & (L["index"] == "flood")].drop(columns="dropped_unit"))


if __name__ == "__main__":
    main()
