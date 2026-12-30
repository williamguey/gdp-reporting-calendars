"""Additional series checks for Tonga and the WDI default calendar group.

UN National Accounts Main Aggregates, Fiscal Year Notes, January 2026
https://unstats.un.org/unsd/snaama/Metadata/Notes
These notes cover UN data. A close WDI match is corroboration of the assigned
months, not independent confirmation. Both can draw from the same source.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panelreg import RES, read

# Current economies explicitly named in the UN exceptions list. Former
# Ethiopia and the former Yemen Arab Republic are separate historical entries.
UN_EXCEPTIONS = set("AFG IRN IND MMR NZL AUS SDN HTI MHL FSM PLW NPL ETH BGD EGY NRU PAK PRI TON".split())


def tonga(g):
    q = read("tonga_gdp.csv").set_index("end_year")
    assert q.index.tolist() == list(range(2015, 2026))
    out = q.iloc[1:].copy()
    out["official_pct"] = q.gdp_2016_17_thousand.pct_change(fill_method=None) * 100
    ton = 100 * np.expm1(g.loc[g.iso3 == "TON"].set_index("t").g / 100)
    for k in (-1, 0, 1):
        out[f"wdi_{k:+d}"] = ton.reindex(out.index + k).to_numpy()
    # Compare adjacent assignments over the same labels available on all three.
    common = out.dropna()
    assert len(common) == 9
    for k in (-1, 0, 1):
        print(k, "RMSE, common labels", np.mean((common[f"wdi_{k:+d}"] - common.official_pct)**2)**.5)
    assert (out["wdi_+0"] - out.official_pct).abs().max() < 1.e-6
    out.to_csv(RES / "tonga_labels.csv", float_format="%.10g")


def calendar_default(g):
    cal = pd.read_csv(RES / "coverage_calendar.csv").query("support == 'default'").set_index("iso3")
    assert not UN_EXCEPTIONS.intersection(cal.index)
    panel = g[g.iso3.isin(cal.index) & g.ok & g.t.between(1980, 2019) & g.g.notna()].copy()
    exposure = read("events_labeled.csv").groupby(["iso3", "cal"]).P64.sum()
    panel["P64"] = [exposure.get((i, y), 0.) for i, y in zip(panel.iso3, panel.t)]
    np.testing.assert_allclose(panel.groupby("iso3").P64.sum(), cal.sort_index().P64, atol=1.e-7)
    panel["gap"] = (panel.g - panel.g_un).abs()
    panel["match"] = panel.gap < .05
    panel["exposure_matched"] = panel.P64 * panel.match
    d = panel.groupby("iso3").agg(rows=("t", "size"), compared=("g_un", "count"), within_005=("match", "sum"),
                                  median_abs_gap=("gap", "median"), exposure=("P64", "sum"),
                                  matched_exposure=("exposure_matched", "sum"))
    d.to_csv(RES / "default_un.csv", float_format="%.10g")
    print("Rows, comparable, close", len(panel), panel.g_un.count(), panel.match.sum())
    for tol in (.01, .05, .50):
        print(tol, "share of exposure", panel.loc[panel.gap < tol, "P64"].sum() / panel.P64.sum())


if __name__ == "__main__":
    data = read("obs.csv")
    tonga(data)
    calendar_default(data)
