"""P64 fiscal influence and the pooled calendar-minus-reporting decomposition.

'only' uses fiscal observations alone (d03). 'split' uses both groups with
separate slopes and common fixed effects (d02). The GDP columns alongside
these weights refer to fiscal lag 1 in the split regression (e04).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panelreg import KS, RES, basis, blocks, fit, load, proj, sample  # noqa: E402

Z = KS.index(0)


def weights(C, R):
    """Project a unit fiscal response at lag 0 onto all residualized calendar columns."""
    w, _, rank, _ = np.linalg.lstsq(C, R[:, Z], rcond=1e-10)
    if rank != C.shape[1]:
        raise ValueError("Calendar coefficients are not identified")
    return w[Z], w[Z + 1], w[Z:len(KS)].sum()  # first block only in the split regression


def influence(variant, d, C, R):
    fiscal = d[d.fy]
    q = basis(fiscal)
    only = weights(proj(C[d.fy], q), proj(R[d.fy], q))

    Q = basis(d)
    f = d.fy.to_numpy(float)[:, None]
    y, cl = d.g.to_numpy(), d.iso3.to_numpy(str)
    c, r = (fit(y, np.hstack([X * f, X * (1 - f)]), Q, cl) for X in (C, R))
    split = weights(c["X"], r["X"])
    j = KS.index(1)
    return dict(variant=variant, n=len(d), economies=d.iso3.nunique(),
                fiscal_obs=len(fiscal), fiscal_economies=fiscal.iso3.nunique(),
                only_lag0=only[0], only_lag1=only[1], only_sum0to3=only[2],
                split_lag0=split[0], split_lag1=split[1], split_sum0to3=split[2],
                calendar=c["b"][j], reporting=r["b"][j], difference=c["b"][j] - r["b"][j],
                se_difference=np.linalg.norm(c["psi"][:, j] - r["psi"][:, j]))


def pooled(d, C, R):
    """Project the reporting fit and its residual separately onto the calendar design."""
    Q = basis(d)
    c, r = (fit(d.g.to_numpy(), X, Q, d.iso3.to_numpy(str)) for X in (C, R))
    gamma = np.linalg.lstsq(c["X"], r["X"], rcond=1e-10)[0]
    offset = np.linalg.lstsq(c["X"], r["u"], rcond=1e-10)[0]
    implied = gamma @ r["b"]
    out = pd.DataFrame(dict(reporting=r["b"], calendar=c["b"], implied_calendar=implied,
                            actual_difference=c["b"] - r["b"], implied_difference=implied - r["b"],
                            residual_offset=offset), index=[f"k={k}" for k in KS])
    # Keep the same two pooled estimators. Change only the fitted outcome
    # used to account for their difference. Both designs have the same FE.
    f = d.fy.to_numpy(float)[:, None]
    split = fit(d.g.to_numpy(), np.hstack([R*f, R*(1-f)]), Q, d.iso3.to_numpy(str))
    fitted = split["X"] @ split["b"]
    change = np.linalg.pinv(c["X"]) - np.linalg.pinv(r["X"])
    out["from_split_fit"] = change @ fitted
    out["from_split_residual"] = change @ split["u"]
    np.testing.assert_allclose(np.linalg.pinv(r["X"]) @ fitted, r["b"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(out.actual_difference, out.from_split_fit + out.from_split_residual,
                               atol=1e-10, rtol=0)
    out.loc["sum0to3"] = out.iloc[Z:].sum()
    np.testing.assert_allclose(out.actual_difference, out.implied_difference + out.residual_offset,
                               atol=1e-10, rtol=0)
    return out.rename_axis("term").reset_index()


def main():
    A, obs = load()
    d = sample(obs)
    C, R, *_ = blocks(A, d, "P64")
    # Drop whole economies, including calendar years of economies that switch regimes.
    rows = [influence("baseline", d, C, R)]
    for i in sorted(d.iso3[d.fy].unique()):
        keep = d.iso3 != i
        rows.append(influence(f"without {i}", d[keep], C[keep], R[keep]))
    # As in e04, remove five GDP rows before restricting to fiscal observations.
    big = pd.Series(R[:, Z], index=d.index).nlargest(5).index
    keep = ~d.index.isin(big)
    rows.append(influence("five largest exposures dropped", d[keep], C[keep], R[keep]))
    effects, parts = pd.DataFrame(rows), pooled(d, C, R)
    effects.to_csv(RES / "influence_P64.csv", index=False)
    parts.to_csv(RES / "influence_pooled_P64.csv", index=False)
    print("Five largest reporting exposures", list(zip(d.loc[big, "iso3"], d.loc[big, "t"])))
    print(effects.round(4).to_string(index=False))
    print(parts.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
