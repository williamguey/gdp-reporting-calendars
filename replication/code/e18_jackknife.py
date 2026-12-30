"""Paired economy jackknife for P64. Run after e01, e04 and e12.

For each sample, refit both matches and all effects after deleting each of its
G economies, including calendar reporters in the separate-slopes regression.
Stack reporting, calendar and their paired differences, including lag sums.
With D_i = b_(-i) - b, CV3 = (G-1)/G D'D, as in e10. se_jackknife_mean
instead centers on the mean deletion estimate (CV3J). No bias correction
is applied to b. The single-row deletion keeps the entire storm history.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b08_concordance import period  # noqa: E402
from e01_main import LM, NAMES  # noqa: E402
from panelreg import KS, RES, basis, blocks, fit, load, read, sample  # noqa: E402

GAP = "calendar - reporting"
KEY = pd.MultiIndex.from_product([["pooled", "fiscal"], ["reporting", "calendar", GAP], NAMES],
                                 names=["group", "match", "term"])


def estimates(d, C, R):
    """Table 5 point estimates and ordinary clustered SEs, in KEY order."""
    Q, y, cl = basis(d), d.g.to_numpy(), d.iso3.to_numpy(str)
    f = d.fy.to_numpy()[:, None]
    rows = []
    for separate in (False, True):
        designs = [np.hstack([X * f, X * ~f]) if separate else X for X in (C, R)]
        c, r = (fit(y, X, Q, cl) for X in designs)
        if any(np.linalg.matrix_rank(z["X"]) < len(z["b"]) for z in (c, r)):
            raise ValueError("Rank deficient exposure design after projection")
        # The fiscal block comes first. Apply each contrast before computing the norm.
        for b, psi in [(r["b"], r["psi"]), (c["b"], c["psi"]),
                       (c["b"] - r["b"], c["psi"] - r["psi"])]:
            values = LM @ b[:len(KS)]
            se = np.linalg.norm(psi[:, :len(KS)] @ LM.T, axis=0)
            rows.extend(zip(values, se))
    return pd.DataFrame(rows, index=KEY, columns=["b", "se"]).assign(n=len(d), clusters=d.iso3.nunique())


def jackknife(A, d):
    C, R, *_ = blocks(A, d, "P64")
    full = estimates(d, C, R)
    omitted = {}
    for iso in sorted(d.iso3.unique()):
        keep = d.iso3 != iso
        omitted[iso] = estimates(d[keep], C[keep], R[keep])
    B = np.stack([x.b.to_numpy() for x in omitted.values()])
    G = len(B)
    D = B - full.b.to_numpy()
    V = (G - 1) / G * (D.T @ D)
    full["se_jackknife"] = np.sqrt(V.diagonal())
    full["se_jackknife_mean"] = np.sqrt((G - 1) / G) * np.linalg.norm(B - B.mean(axis=0), axis=0)
    # The one-dimensional paired calculation must agree with the covariance formula.
    for g in ("pooled", "fiscal"):
        i, j, k = (KEY.get_locs([g, m, slice(None)]) for m in ("calendar", "reporting", GAP))
        np.testing.assert_allclose(V[k, k], V[i, i] + V[j, j] - 2 * V[i, j], atol=1e-10, rtol=0)
    return full, pd.concat(omitted, names=["iso3"]), pd.DataFrame(V, index=KEY, columns=KEY)


def check(original, adjusted):
    full, omitted, _ = original
    main = pd.read_csv(RES / "main_estimates_P64.csv").set_index(KEY.names)
    cols = ["b", "se", "n", "clusters"]
    errors = [np.abs(full[cols].to_numpy() - main.loc[KEY, cols].to_numpy()).max()]
    ref = pd.read_csv(RES / "sensitivity_P64.csv")
    variants = {"baseline": full, "+ Puerto Rico corrected": adjusted[0]}
    variants.update({"without " + iso: rows.droplevel(0) for iso, rows in omitted.groupby(level="iso3")})
    use = ref.variant.isin(["baseline", "+ Puerto Rico corrected"]) | ref.variant.str.fullmatch("without [A-Z]{3}")
    for row in ref[use].itertuples():
        table = variants[row.variant]
        term = "sum0to3" if row.term == "cumulative" else row.term
        for match, field in [("calendar", "calendar"), ("reporting", "reporting"), (GAP, "difference")]:
            want = [getattr(row, field), getattr(row, "se_" + field), row.n, row.economies]
            got = table.loc[(row.group, match, term), cols]
            errors.append(np.abs(got.to_numpy() - want).max())
    for row in pd.read_csv(RES / "influence_P64.csv").itertuples():
        if row.variant != "five largest exposures dropped":
            got = variants[row.variant].loc[("fiscal", GAP, "k=1"), cols]
            errors.append(np.abs(got.to_numpy() - [row.difference, row.se_difference, row.n, row.economies]).max())
    np.testing.assert_allclose(errors, 0, atol=1e-9, rtol=0)
    print(f"e01, e04 and e12 point estimates, clustered errors and counts: largest gap {max(errors):.3g}")


def main(out=RES):
    A, obs = load()
    d = sample(obs)
    C, R, *_ = blocks(A, d, "P64")
    z = KS.index(0)
    top = d.assign(reporting=R[:, z], calendar=C[:, z]).nlargest(5, "reporting")
    print(top[["iso3", "t", "fy", "reporting", "calendar"]].to_string(index=False))
    idx = top.index[top.fy].item()
    iso, label = d.at[idx, "iso3"], int(d.at[idx, "t"])
    start, end = period(iso, label)
    e = read("events_labeled.csv")
    storms = e.loc[(e.iso3 == iso) & (e.rep == label) & (e.P64 > 0),
                   ["iso3", "sid", "name", "date", "cal", "rep", "P64"]].copy()
    storms["period_start"], storms["period_end"] = start.isoformat(), end.isoformat()
    if not storms.date.between(start.isoformat(), end.isoformat()).all():
        raise ValueError("Storm outside the identified reporting period")
    np.testing.assert_allclose(storms.P64.sum(), R[idx, z], atol=1e-10, rtol=0)
    print(storms.to_string(index=False))

    # Reproduce the e04 alternative for every included Puerto Rico label.
    adjusted = d.copy()
    pri = d.iso3 == "PRI"
    rates = read("pri_growth.csv").set_index("fiscal_year").corrected_pct
    adjusted.loc[pri, "g"] = 100 * np.log1p(d.loc[pri, "t"].map(rates) / 100)
    if not np.isfinite(adjusted.g).all():
        raise ValueError("Incomplete corrected growth series")
    runs = {"": jackknife(A, d), "adjusted_": jackknife(A, adjusted)}
    check(runs[""], runs["adjusted_"])
    runs["single_"] = jackknife(A, d.drop(idx))
    runs["adjusted_single_"] = jackknife(A, adjusted.drop(idx))
    runs["without_PRI_"] = jackknife(A, d[~pri])
    for name in ("", "adjusted_", "single_", "adjusted_single_"):
        pd.testing.assert_frame_equal(runs[name][1].loc["PRI"], runs["without_PRI_"][0].drop(
            columns=["se_jackknife", "se_jackknife_mean"]), atol=1e-9, rtol=0)

    storms.to_csv(out / "jackknife_events_P64.csv", index=False)
    for name, (table, omitted, cov) in runs.items():
        table.to_csv(out / f"jackknife_{name}P64.csv")
        omitted.to_csv(out / f"jackknife_{name}omissions_P64.csv")
        if name in ("", "adjusted_"):
            cov.to_csv(out / f"jackknife_{name}covariance_P64.csv")
        print(name or "WDI", table.xs(GAP, level="match").round(4).to_string(), sep="\n")


if __name__ == "__main__":
    main()
