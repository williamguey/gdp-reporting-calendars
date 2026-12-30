"""Inject a one-quarter output loss and trace its contribution to annual coefficients.

Use the four windows and the balanced set of labels across windows in e05.
The scale of the eight quarterly levels cancels in annual log growth. Seven
consecutive log changes suffice. Preserve actual within-year GDP weights.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e05_quarterly import KS, YEARS, panel, dummies
from panelreg import DATA, RES, read, fit


def main():
    P = panel()
    Q = dummies(P.iso3, P.t)
    groups = P.iso3.to_numpy(str)
    q = read('quarterly_growth.csv')
    growth = q.set_index(['iso3', 4*q.year + q.quarter - 1]).g
    e = pd.read_csv(DATA / 'events_labeled.csv', parse_dates=['date'])
    exposure = e.groupby(['iso3', 4*e.date.dt.year + e.date.dt.quarter - 1]).P64.sum()

    def lookup(series, t, fill):
        idx = pd.MultiIndex.from_arrays([np.repeat(groups, t.shape[1]), t.ravel()])
        return series.reindex(idx, fill_value=fill).to_numpy().reshape(t.shape)

    start = 4 * P.t.to_numpy()[:, None]
    def annual(offset):
        return np.column_stack([lookup(exposure, start + offset - 4*k + np.arange(4), 0.).sum(axis=1)
                                for k in KS])

    def aggregate(level):
        return 100 * np.log(level[:, 4:].sum(axis=1) / level[:, :4].sum(axis=1))

    Xc = annual(0)
    out = []
    for name, offset in YEARS.items():
        t = start + offset + np.arange(-4, 4)
        g = lookup(growth, t[:, 1:], np.nan)
        level = np.exp(np.cumsum(np.column_stack([np.zeros(len(P)), g]), axis=1) / 100)
        y = aggregate(level)
        np.testing.assert_allclose(y, P[name], atol=1e-7, rtol=0.)
        shocked = level * np.exp(-.04 * lookup(exposure, t, 0.))
        dy = aggregate(shocked) - y
        Xr = annual(offset)
        r, c = [fit(dy, X, Q, groups) for X in (Xr, Xc)]
        R, C = [fit(y, X, Q, groups) for X in (Xr, Xc)]
        for delta, base, X in [(r, R, Xr), (c, C, Xc)]:
            change = fit(y + dy, X, Q, groups)['b'] - base['b']
            np.testing.assert_allclose(change, delta['b'], atol=1.e-10)
        G = np.linalg.lstsq(c['X'], r['X'], rcond=None)[0]
        implied = G @ r['b']
        se = np.linalg.norm(C['psi'] - R['psi'], axis=0)
        for j, k in enumerate(KS):
            out.append(dict(year_end=name, lag=k, reporting=r['b'][j], calendar=c['b'][j],
                            implied=implied[j], shift=c['b'][j]-r['b'][j],
                            original_pair_se=se[j]))
    z = pd.DataFrame(out)
    print(z[z.lag.between(-1, 2)].round(4).to_string(index=False))
    z.to_csv(RES / 'pulse_P64.csv', index=False)


if __name__ == '__main__':
    main()
