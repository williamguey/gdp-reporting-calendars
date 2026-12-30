"""Compact inputs for the application to IMF WP 26/106 (needs its public archive).

published_panel.csv    : the study's estimation sample (Appendix Table A1, h = 0): growth with
                         and without the 99th-percentile fill for missing values, lagged growth,
                         and the five annual indices at lags 0-2.
published_tableA1.csv  : the 48 published coefficients and standard errors (All, EMDE, AE).
published_redated.csv  : the fifteen index values averaged over the reporting year instead,
                         for fiscal reporters whose growth in the study is the WDI one.
Checks written to results: rebuilt indices against the study's annual file, and the label
carried by the study's GDP series.
"""
import datetime as dt
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b08_concordance import FISCAL, period, rule  # noqa: E402
from fetchlib import RAW  # noqa: E402
from gdpio import unama, wdi_growth, weo  # noqa: E402
from panelreg import DATA, RES  # noqa: E402

Z = RAW / "zenodo_20675989"; V = ["storm", "flood", "drought", "heat", "cold"]
DAYS = pd.date_range("1940-01-01", "2023-12-31"); YR = DAYS.year.to_numpy(); DOY = DAYS.day_of_year.to_numpy()
name = lambda v, k: v if k == 0 else f"L{k if k > 1 else ''}.{v}"


def stata(n):
    return pd.read_stata(Z / (n + "_dta") / (n + ".dta"), convert_categoricals=False)


def table_a1():
    """Coefficients and standard errors in the h = 0 column of the archive's three RTF tables."""
    out = []; W = [name(v, k) for k in range(3) for v in V]; num = lambda s: float(re.sub(r"[^0-9.\-]", "", s))
    for grp in ("All", "EMDE", "AE"):
        t = next(Z.rglob(f"TableA1_{grp}.rtf")).read_text(encoding="latin-1")
        T = [[re.sub(r"\\'[0-9a-f]{2}|\\[a-z]+-?\d*\s?|[{}]", "", c).strip() for c in re.sub(r"\\cellx\d+", "", r).split(r"\cell")] for r in t.split(r"\row")]
        for k, row in enumerate(T[:-1]):
            lab = row[0].split("\n")[-1].strip().replace("L.gGDP_w", "L.g")
            if lab in ["L.g", *W]: out.append(dict(sample=grp, term=lab, published=num(row[1]), published_se=num(T[k + 1][1])))
    assert len(out) == 48; return pd.DataFrame(out)


def pstata(x, p):
    """Percentile as in summarize, detail."""
    x = np.sort(x.dropna().to_numpy(float)); k = len(x) * p / 100; i = int(np.floor(k)); return (x[i - 1] + x[i]) / 2 if k == i else x[i]


def panel():
    """The study's annual file, following NRVZ_2026_AppendixTableA1.do.

    The study's code runs `replace gGDP_w = r(p99) if gGDP > r(p99)`. Stata orders missing
    values above every number, so missing growth receives the 99th percentile (column g_fill).
    Column g leaves missing growth missing.
    """
    w = stata("gadm0_year_extremeWeather_1940-2023"); g = stata("rGDP"); c = stata("countryclassification")
    d = w.merge(g, on=["iso3", "year"], how="outer", indicator=True); d = d[(d.year >= 1970) & (d._merge != "left_only") & (d.countryname != "Kosovo")].drop(columns="_merge")
    d = d.merge(c[["iso3", "classification"]], on="iso3", how="outer")
    for n, k in {"Cuba": "EMDE", "Greenland": "AE", "New Caledonia": "AE", "Palestine": "EMDE", "French Polynesia": "AE", "US Virgin Islands": "AE"}.items():
        d.loc[d.countryname == n, "classification"] = k
    a, b = pstata(d.gGDP, 1), pstata(d.gGDP, 99); d["g"] = d.gGDP.astype(float).clip(a, b); d["g_fill"] = d.g.where(d.gGDP.notna(), b); s = "avg_annual_"
    d["storm"], d["flood"], d["heat"] = (d[s + x + "_sa30yr"].astype(float) for x in ("storm", "floodp95", "heatwavep95"))
    d["drought"], d["cold"] = (-d[s + x + "_sa30yr"].astype(float) for x in ("drydayp5", "coldwavep5"))
    return d.dropna(subset=["year"]).astype({"year": int}).sort_values(["iso3", "year"], ignore_index=True)


def design(d):
    q = d.groupby("iso3"); prev = lambda v, k: q[v].shift(k).where(q.year.shift(k) == d.year - k)
    X = pd.DataFrame({"iso3": d.iso3, "year": d.year, "classification": d.classification.fillna(""), "gGDP": d.gGDP.astype(float), "g_fill": d.g_fill, "g": d.g, "L.g_fill": prev("g_fill", 1), "L.g": prev("g", 1), **{name(v, k): prev(v, k) if k else d[v] for k in range(3) for v in V}})
    return X[X.drop(columns=["g", "L.g", "gGDP"]).notna().all(axis=1) & X.classification.ne("")].reset_index(drop=True)


def daily(v):
    """Economy x day array of population-weighted values."""
    f = f"_data_gadm0_era_{v}_pop_2015_daily"; d = pd.read_csv(Z / (f + "_csv") / (f + ".csv"), usecols=["day", "gadm0", v], dtype={"day": "category", "gadm0": "category"}, keep_default_na=False, na_values=[""])
    day = pd.to_datetime(d.day.cat.categories); j = (day - DAYS[0]).days.to_numpy()[d.day.cat.codes]; i = d.gadm0.cat.codes.to_numpy(); ok = (j >= 0) & (j < len(DAYS))
    X = np.full((len(d.gadm0.cat.categories), len(DAYS)), np.nan); X[i[ok], j[ok]] = d[v].to_numpy(float)[ok]; return list(d.gadm0.cat.categories), X


def anomalies(X):
    """Standardized by the mean and s.d. of the same day of year in the 30 preceding years (all 30 needed)."""
    n, ny = len(X), 84; C = np.full((n, ny, 366), np.nan); C[:, YR - 1940, DOY - 1] = X
    A = np.full_like(C, np.nan)
    for y in range(30, ny):                               # direct moments: differences of running sums are not exact when a day is always dry
        B = C[:, y - 30:y]; ok = np.isfinite(B).all(axis=1); m = B.mean(axis=1); sd = np.where(B.max(axis=1) > B.min(axis=1), B.std(axis=1, ddof=1), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            A[:, y] = np.where(ok, (C[:, y] - m) / sd, np.nan)
    A[~np.isfinite(A)] = np.nan; return A[:, YR - 1940, DOY - 1]


def runs(tag, miss, need):
    """Days inside runs of at least `need` tagged days, with the run identifiers of the study's code
    (a run that starts right after a missing day keeps the identifier of the run before)."""
    n, T = tag.shape; out = np.zeros_like(tag)
    for i in range(n):
        t = tag[i]; prev0 = np.r_[True, ~t[:-1] & ~miss[i, :-1]]; new = t & prev0; sid = np.cumsum(new)
        st = t & ~np.r_[False, t[:-1]]; idx = np.arange(T); start = np.maximum.accumulate(np.where(st, idx, -1)); length = np.where(t, idx - start + 1, 0)
        mx = np.zeros(sid.max() + 1); np.maximum.at(mx, sid, length); out[i] = t & (np.where(sid > 0, mx[sid], length) >= need)
    return out


def indices():
    """The study's five daily indices, definitions from NRVZ_01_cleanData.do."""
    iso, G = daily("gust"); A = anomalies(G); w = A[(G > 17) & (G <= 32) & np.isfinite(A)]; cut = w.mean() + w.std(ddof=1)
    out = {"storm": np.where(np.isfinite(A), np.where(A >= cut, A, 0), np.nan)}
    iso2, P = daily("pre"); assert iso2 == iso; A = anomalies(P); a = pd.Series(A[np.isfinite(A)]); hi, lo = pstata(a, 95), pstata(a, 5); m = ~np.isfinite(A); B = np.where(m, 0, A)
    out["flood"] = np.where(m, np.nan, B * runs(~m & (B >= hi), m, 7)); out["drought"] = np.where(m, np.nan, -B * (~m & (B <= lo)))
    iso3, H = daily("tmpmax"); assert iso3 == iso; A = anomalies(H); a = pd.Series(A[np.isfinite(A)]); hi, lo = pstata(a, 95), pstata(a, 5); m = ~np.isfinite(A); B = np.where(m, 0, A)
    out["heat"] = np.where(m, np.nan, B * runs(~m & (B >= hi), m, 3)); out["cold"] = np.where(m, np.nan, -B * runs(~m & (B <= lo), m, 3))
    print("storm cutoff in standard deviations %.3f" % cut); return iso, out


def cached():
    f = RAW / "derived" / "nrvz_daily_indices.npz"
    if not f.exists():
        iso, S = indices(); np.savez(f, iso=np.array(iso), **{v: S[v].astype(np.float32) for v in V})
    z = np.load(f); return list(z["iso"]), {v: z[v].astype(float) for v in V}


def mean_over(S, i, a, b):
    j0, j1 = (pd.Timestamp(a) - DAYS[0]).days, (pd.Timestamp(b) - DAYS[0]).days
    if j0 < 0 or j1 >= len(DAYS):
        return np.nan
    x = S[i, j0:j1 + 1]; return x[np.isfinite(x)].mean() if np.isfinite(x).any() else np.nan


def back(x, k):
    return dt.date(x.year - k, x.month, 28 if (x.month, x.day) == (2, 29) else x.day)


def fiscal(i, y):
    """Label y of economy i has a documented fiscal window, the same as label y-1."""
    r, q = (rule(i, t) if i in FISCAL else "CAL" for t in (y, y - 1)); return r not in (None, "CAL") and r[4] != (1, 1, 0) and q not in (None, "CAL") and q[4] == r[4]


def selection_counts(panel, gap, chosen):
    """Count both screens for each economy receiving at least one adjustment."""
    x = panel[["iso3","year"]].copy()
    x["close"] = gap < .05
    x = x[x.iso3.isin(chosen.iso3)].copy()
    x["stable"] = [fiscal(i,y) for i,y in zip(x.iso3,x.year)]
    x["close_stable"] = x.close & x.stable
    x["selected"] = pd.MultiIndex.from_frame(x[["iso3","year"]]).isin(
        pd.MultiIndex.from_frame(chosen[["iso3","year"]]))
    return x.groupby("iso3").agg(
        n=("year","size"), start=("year","min"), end=("year","max"),
        below_0_05=("close","sum"), stable=("stable","sum"),
        below_0_05_stable=("close_stable","sum"), selected=("selected","sum"))


def main():
    d0 = panel(); D = design(d0); iso, S = cached(); at = {c: i for i, c in enumerate(iso)}; rows = []
    for v in V:                                           # calendar-year averages against the study's annual file
        A = np.column_stack([np.nanmean(S[v][:, YR == y], axis=1) for y in range(1970, 2024)]); q = d0[d0.iso3.isin(at) & d0[v].notna()]; x = A[q.iso3.map(at).to_numpy(), q.year.to_numpy() - 1970]
        rows.append(dict(index=v, n=len(q), max_abs_gap=np.nanmax(np.abs(x - q[v])), mean_abs_gap=np.nanmean(np.abs(x - q[v])), correlation=np.corrcoef(x, q[v])[0, 1]))
    C = pd.DataFrame(rows); C.to_csv(RES / "published_index_check.csv", index=False); print(C.to_string(index=False))
    w = wdi_growth().set_index(["iso3", "year"]).g; wd = np.array([w.get((i, y), np.nan) for i, y in zip(D.iso3, D.year)]); gap = np.abs(100 * np.log1p(D.gGDP / 100) - wd)
    eq = (gap < .05).groupby(D.iso3).mean(); same = (gap < .5) & D.iso3.map(eq).ge(.5)          # the economy carries the WDI series and this label year agrees
    out = []
    for i, y, s in zip(D.iso3, D.year, same):
        if s and i in at and fiscal(i, y):
            a, b = period(i, y); out.append(dict(iso3=i, year=y, **{name(v, k): mean_over(S[v], at[i], back(a, k), back(b, k)) for k in range(3) for v in V}))
    R = pd.DataFrame(out); table_a1().to_csv(DATA / "published_tableA1.csv", index=False)
    D.drop(columns="gGDP").to_csv(DATA / "published_panel.csv", index=False, float_format="%.9g"); R.to_csv(DATA / "published_redated.csv", index=False, float_format="%.9g")
    selection_counts(D, gap, R).to_csv(DATA / "weather_screen.csv", lineterminator="\n")
    print("sample", len(D), "economies", D.iso3.nunique(), "| missing growth", int(D.g.isna().sum()), "| re-dated", len(R), "economies", R.iso3.nunique(), "| re-dated values missing", int(R.isna().sum().sum()))
    # which label does the study's GDP series use? compare growth with WDI at shifts of -1, 0, +1 and with UN and WEO
    g = d0[["iso3", "year", "gGDP"]].dropna(); g["g"] = 100 * np.log1p(g.gGDP / 100); rows = []; src = (("wdi", wdi_growth()), ("un", unama()), ("weo", weo()))
    for i in sorted(FISCAL):
        a = g[g.iso3 == i].set_index("year").g; q = dict(iso3=i, n=len(a))
        for nm, G in src:
            b = G[G.iso3 == i].set_index("year").g
            for k in (-1, 0, 1):
                e = (a - b.rename(index=lambda y: y + k)).loc[1981:2019].dropna(); q[f"{nm}{k:+d}"] = np.nan if len(e) < 8 else float(np.sqrt((e ** 2).mean()))
                if nm == "wdi" and k == 0: q["share_equal_wdi"] = float((e.abs() < .01).mean()) if len(e) else np.nan
                if nm == "un" and k == 0: q["share_equal_un"] = float((e.abs() < .05).mean()) if len(e) else np.nan
        rows.append(q)
    L = pd.DataFrame(rows); L.to_csv(RES / "published_gdp_labels.csv", index=False); pd.set_option("display.width", 220); print("RMSE of the study's growth against other series; +1 = other series moved one label later"); print(L.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
