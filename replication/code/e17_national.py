"""Secondary documentation and numerical checks of calendar-default exposures."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panelreg import RES, read

def main():
    default = pd.read_csv(RES/"coverage_calendar.csv").query("support == 'default'")
    doc = read("national_basis.csv")
    z = default[["iso3","name","country_years","P64"]].merge(doc, how="left", validate="one_to_one")
    assert set(doc.iso3) <= set(default.iso3)
    z["share_default"] = z.P64 / z.P64.sum()
    z["bea_calendar"] = z.iso3.isin(["ASM","MNP","VIR","GUM"])
    levels = read("vir_bea.csv")
    wdi = read("obs.csv").query("iso3=='VIR'").set_index("t").g
    levels["bea_growth"] = 100*np.log(levels.real_gdp_millions).diff()
    levels["wdi_growth"] = levels.year.map(wdi)
    levels["abs_gap_log_points"] = (levels.bea_growth-levels.wdi_growth).abs()
    assert levels.abs_gap_log_points.count()==10 and levels.abs_gap_log_points.max()<1.e-6
    levels.to_csv(RES/"vir_growth.csv",index=False,float_format="%.10g")
    z = z.sort_values("P64", ascending=False)
    z.to_csv(RES/"default_evidence.csv",index=False,float_format="%.10g")
    print("National calendar entries", z.basis.count(), "of", len(z),
          "exposure share", z.loc[z.basis.eq("calendar"),"share_default"].sum())
    # National real GDP series, kept separate by source and base year.
    levels = read("national_real.csv")
    assert set(levels.iso3) == set(z.head(6).iso3)
    assert levels.groupby("iso3").year.diff().dropna().eq(1).all()
    levels["pct"] = 100 * levels.groupby("iso3").gdp_constant_local_units.pct_change(fill_method=None)
    levels["source"] = "MADT2025"
    rates = pd.concat([levels.dropna()[["iso3","year","source","pct"]],read("island_rates.csv")],
                       ignore_index=True)
    h = read("obs.csv").set_index(["iso3","t"]).g
    e = read("events_labeled.csv").groupby(["iso3","cal"]).P64.sum()
    rates = rates[rates.year <= 2019].copy()
    labels = list(zip(rates.iso3,rates.year))
    rates["P64"] = [e.get(key,0.) for key in labels]
    for k in (-1,0,1):
        rates[f"wdi_{k:+d}"] = [100*np.expm1(h.get((i,t+k),np.nan)/100) for i,t in labels]
    rates["abs_gap_pp"] = (rates["wdi_+0"]-rates.pct).abs()
    rates.to_csv(RES/"national_growth.csv",index=False,float_format="%.10g")
    print(rates.query("P64>.5 and year>=2015").round(4).to_string(index=False))

if __name__ == "__main__":
    main()
