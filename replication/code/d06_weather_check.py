"""Optional check against raw/ (daily indices and the study's annual file, both only read).

1. Annual means rebuilt from the daily indices against the study's annual file, 1970-2023, and
   the cause of the gaps in heat.
2. Calendar-year means rebuilt for the 543 re-dated rows and their two lags, saved in
   weather_rebuilt.csv. From the study's value to the rebuilt value is reconstruction error, from
   the rebuilt value to the re-dated value is timing alone. e10_weather.py reads the file if present.
3. The re-dated values, recomputed from the daily indices and the documented GDP windows.

valid_days in the output is the smallest number of days with a defined value behind any of the
fifteen calendar-year means of a row, valid_days_reporting the same for the reporting windows.
"""
import datetime as dt
import sys
from pathlib import Path

sys.dont_write_bytecode = True                             # leaves no cache in the replication folder
HERE = Path(__file__).resolve().parent
CODE = HERE
sys.path.insert(0, str(CODE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from b08_concordance import period  # noqa: E402
from panelreg import DATA, RES, read  # noqa: E402

from fetchlib import RAW
OUT = DATA
NAME = "gadm0_year_extremeWeather_1940-2023"; FIRST = dt.date(1940, 1, 1); YEARS = range(1970, 2024)
V = dict(storm=("storm", 1), flood=("floodp95", 1), drought=("drydayp5", -1), heat=("heatwavep95", 1), cold=("coldwavep5", -1))   # column of the study and the sign it applies
W = [p + v for p in ("", "L.", "L2.") for v in V]
day = lambda d: (d - FIRST).days
back = lambda d, k: dt.date(d.year - k, d.month, 28 if (d.month, d.day) == (2, 29) else d.day)


def main():
    P, R = read("published_panel.csv").set_index(["iso3", "year"])[W], read("published_redated.csv")
    z = np.load(RAW / "derived" / "nrvz_daily_indices.npz"); iso = [str(x) for x in z["iso"]]; at = {c: i for i, c in enumerate(iso)}; red = [at[c] for c in sorted(set(R.iso3))]
    a = pd.read_stata(RAW / "zenodo_20675989" / f"{NAME}_dta" / f"{NAME}.dta", convert_categoricals=False).set_index(["iso3", "year"])
    cal = [[(dt.date(y - k, 1, 1), dt.date(y - k, 12, 31)) for k in range(3)] for y in R.year]; rep = [[tuple(back(d, k) for d in period(i, y)) for k in range(3)] for i, y in zip(R.iso3, R.year)]
    B, F = R[["iso3", "year"]].copy(), {}; days = {"valid_days": [], "valid_days_reporting": []}
    for v, (col, sign) in V.items():
        X = z[v].astype(float); ok = np.isfinite(X); S, N = (np.concatenate([np.zeros((len(iso), 1)), np.cumsum(M, axis=1)], axis=1) for M in (np.where(ok, X, 0), ok))

        def mean(i, w):
            j0, j1 = day(w[0]), day(w[1]) + 1
            if j1 >= S.shape[1]: return np.nan, np.nan        # window runs past 2023
            n = N[i, j1] - N[i, j0]; return ((S[i, j1] - S[i, j0]) / n if n else np.nan), n
        M = np.array([[mean(i, (dt.date(y, 1, 1), dt.date(y, 12, 31))) for y in YEARS] for i in range(len(iso))])
        A = sign * a[f"avg_annual_{col}_sa30yr"].astype(float).unstack().reindex(index=iso, columns=YEARS).to_numpy(); gap = np.abs(M[..., 0] - A); bad = np.argwhere(gap > 1e-6)
        assert (np.isfinite(A) == np.isfinite(M[..., 0])).all(); few = np.isfinite(A) & (M[..., 1] < 360)
        print(f"{v:8s}{np.isfinite(A).sum()} economy-years, largest gap {np.nanmax(gap):.1e}, above 1e-6: {len(bad)}; fewer than 360 defined days: {few.sum()}, in re-dated economies {few[red].sum()}")
        if len(bad):
            j = day(dt.date(1970, 1, 1)); s = X[bad[:, 0], j:j + 3]; print("        ", ", ".join(f"{iso[i]} {YEARS[t]} ({A[i, t] - M[i, t, 0]:+.4f})" for i, t in bad))
            print("         no value defined before 1970:", not ok[:, :j].any(), "| each gap is a run whose first two days, 1-2 January 1970, are left out of the rebuilt series:", bool((bad[:, 1] == 0).all() and (s[:, :2] == 0).all() and (s[:, 2] > 0).all()))
        for tag, win in (("valid_days", cal), ("valid_days_reporting", rep)):
            q = np.array([[mean(at[i], w) for w in ws] for i, ws in zip(R.iso3, win)]); days[tag].append(q[..., 1])
            for k, p in enumerate(("", "L.", "L2.")): (B if tag == "valid_days" else F)[p + v] = q[:, k, 0]
        if v == "flood":
            print("         last defined day for Fiji:", FIRST + dt.timedelta(days=int(np.flatnonzero(ok[at["FJI"]])[-1])))
            for c, y in (("MLI", 1992), ("SEN", 1979), ("EGY", 2019)):
                x = X[at[c], day(dt.date(y, 1, 1)):day(dt.date(y, 12, 31)) + 1]; k = np.flatnonzero(x > 0); print(f"         {c} {y}: {len(k)} flood days from {dt.date(y, 1, 1) + dt.timedelta(days=int(k[0]))}, largest {np.nanmax(x):.0f} standard deviations, {np.nanmax(x) / np.nansum(x):.0%} of the annual value")
    B = B[["iso3", "year"] + W]; old = P.loc[pd.MultiIndex.from_frame(R[["iso3", "year"]])].to_numpy(); F = pd.DataFrame(F)[W].to_numpy()
    print(f"re-dated rows: rebuilt against archived calendar values, largest gap {np.abs(B[W].to_numpy() - old).max():.1e}; recomputed against stored re-dated values {np.nanmax(np.abs(F - R[W].to_numpy())):.1e}, same cells missing: {(np.isnan(F) == R[W].isna().to_numpy()).all()}")
    for tag, q in days.items(): B[tag] = np.nanmin(np.concatenate(q, axis=1), axis=1).astype(int)
    print("earliest day used by a re-dated row:", min(w[2][0] for w in rep), "| fewest defined days, calendar and reporting windows:", B.valid_days.min(), B.valid_days_reporting.min())
    B.to_csv(OUT / "weather_rebuilt.csv", index=False, float_format="%.9g", lineterminator="\n")


if __name__ == "__main__":
    main()
