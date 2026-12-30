"""Vary the selection rule for applying WDI dates to the five-index regression."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e06_published import estimate, twoway, W, V
from panelreg import RES, read


def compare(p, new, scenario):
    cal = p[W].to_numpy(float)
    rep = cal.copy()
    at = p.index.get_indexer(new.index)
    assert (at >= 0).all() and new.index.is_unique
    rep[at] = np.where(new[W].isna(), cal[at], new[W])
    d = p.reset_index()
    q = twoway(d)
    c, r = (estimate(d, d.g_fill.to_numpy(), np.column_stack([d['L.g_fill'], z]), q)
            for z in (cal, rep))
    weights = np.linalg.lstsq(c['X'], r['X'][:, 1:6], rcond=None)[0][1:]
    residuals = (c['X'] @ c['A'])[:, 1:6]
    shares = (residuals[at]**2).sum(0) / (residuals**2).sum(0)
    se = np.linalg.norm(c['psi'] - r['psi'], axis=0)
    return [dict(scenario=scenario, rows=len(p), eligible=len(new), economies=new.index.get_level_values(0).nunique(),
                 index=v, calendar=c['b'][j+1], reporting=r['b'][j+1], se_calendar=np.sqrt(c['V'][j+1,j+1]),
                 difference=c['b'][j+1]-r['b'][j+1], se_difference=se[j+1],
                 share=shares[j], weight0=weights[j,j], weight1=weights[5+j,j])
            for j, v in enumerate(V)]


def main():
    load = lambda name: read(name + '.csv').set_index(['iso3', 'year'])
    p, base, full = map(load, ['published_panel', 'published_redated', 'scenario'])
    pd.testing.assert_frame_equal(base, full.loc[base.index])
    screen = read('weather_screen.csv').set_index('iso3')
    assert (screen.selected == base.groupby(level=0).size()).all()
    assert (2*screen.below_0_05 >= screen.n).all()
    keep_stable = screen.index[2*screen.below_0_05_stable >= screen.stable]
    restricted = base.loc[base.index.get_level_values(0).isin(keep_stable)]
    rows = []
    for name, s in [('screened',base), ('all_windows',full),
                    ('exclude_Myanmar',base.drop(index='MMR',level=0)),
                    ('stable_denominator',restricted)]:
        rows.extend(compare(p, s, name))
        keep = p.index.get_level_values(0).isin(s.index.get_level_values(0))
        rows.extend(compare(p[keep], s, name+'_economies'))
    z = pd.DataFrame(rows)
    z.to_csv(RES/'weather_scenario.csv', index=False, float_format='%.10g')
    print(z.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
