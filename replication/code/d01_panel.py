"""Event table with both labels, the economy-year table and economy attributes.

events_labeled.csv : one row per country-event (winds of 34 kt or more somewhere),
                     calendar label, reporting label, share of each year left.
obs.csv            : economy x label year, growth, window shares, sample flags; g_un is UN growth where the UN
                     label covers the same months (not for fiscal-year labels of Australia and Samoa).
economies.csv      : region, income group, main basin, 2015 population.
"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b08_concordance import CAL, FR, DROP, rule, under, window  # noqa: E402
from fetchlib import RAW  # noqa: E402
from gdpio import unama, wdi, wdi_growth  # noqa: E402
from panelreg import DATA, IDX, YEARS  # noqa: E402


def main():
    e = pd.read_pickle(RAW / "derived" / "events.pkl"); e = e[(e.P34 > 0) & ~e.iso3.isin(DROP)].copy(); e["date"] = e.t_local.dt.date
    e["cal"] = [d.year for d in e.date]; e["left_cal"] = [under(CAL, d)[1] for d in e.date]
    z = [under(FR.get(i, CAL), d) for i, d in zip(e.iso3, e.date)]; e["rep"] = [a for a, _ in z]; e["left_rep"] = [b for _, b in z]
    e["fiscal_reporter"] = e.iso3.isin(FR)
    e["supported"] = [rule(i, L) is not None and (rule(i, L) == "CAL" or rule(i, L)[4] == FR[i][4]) for i, L in zip(e.iso3, e.rep)]
    e = e.sort_values(["date", "iso3"], ignore_index=True)
    cols = ["sid", "name", "basin", "iso3", "date", "cal", "rep", "left_cal", "left_rep", "fiscal_reporter", "supported"] + list(IDX) + ["Vbar", "vmax_kt"]
    e[cols].round(10).to_csv(DATA / "events_labeled.csv", index=False)
    g = wdi_growth().rename(columns={"year": "t"}); iso = sorted(set(e.iso3) & set(g.iso3))
    m = e[e.iso3.isin(iso) & e.cal.between(YEARS[0], YEARS[-1])]
    bas = m.groupby("iso3").basin.agg(lambda s: s.value_counts().index[0])        # basin with most of the economy's events, for rotation by basin
    pop = wdi("SP.POP.TOTL").rename(columns={"year": "t", "value": "pop"}).sort_values(["iso3", "t"])
    pop["gpop"] = 100 * pop.groupby("iso3")["pop"].transform(lambda s: np.log(s).diff())
    meta = pd.read_csv(RAW / "wdi_current_country" / "WDICountry.csv", keep_default_na=False).set_index("Country Code")
    p = pd.MultiIndex.from_product([iso, range(1980, 2026)], names=["iso3", "t"]).to_frame(index=False)
    p = p.merge(g, how="left").merge(pop[["iso3", "t", "gpop"]], how="left"); p["gpc"] = p.g - p.gpop
    p["region"] = p.iso3.map(meta["Region"]); p["basin"] = p.iso3.map(bas)
    R = [rule(i, t) for i, t in zip(p.iso3, p.t)]; Q = [rule(i, t - 1) for i, t in zip(p.iso3, p.t)]
    p["fy"] = [r not in (None, "CAL") and r[4] != (1, 1, 0) for r in R]
    p["ok"] = [r is not None and (r == "CAL" or (q not in (None, "CAL") and q[4] == r[4]) or (r[4] == (1, 1, 0))) for r, q in zip(R, Q)]
    p = p.merge(unama().rename(columns={"year": "t", "g": "g_un"}), on=["iso3", "t"], how="left"); p.loc[p.fy & p.iso3.isin(["AUS", "WSM"]), "g_un"] = np.nan
    s = []
    for i, t, r in zip(p.iso3, p.t, R):
        w = window(CAL, t) if r in (None, "CAL") else window(r, t); n = (w[1] - w[0]).days + 1
        s.append([max(0, (min(w[1], dt.date(y, 12, 31)) - max(w[0], dt.date(y, 1, 1))).days + 1) / n for y in (t - 1, t, t + 1)])
    p[["w_prev", "w_same", "w_next"]] = np.round(s, 6)
    assert (p.region != "").all() and p.basin.notna().all()
    p.drop(columns="gpop").round(6).to_csv(DATA / "obs.csv", index=False)
    pd.DataFrame(dict(iso3=iso, name=[meta["Short Name"][i] for i in iso], region=[meta["Region"][i] for i in iso], income=[meta["Income Group"][i] for i in iso], basin=bas.reindex(iso).tolist(),
                      population_2015=pop[pop.t == 2015].set_index("iso3")["pop"].reindex(iso).to_numpy(), fiscal_reporter=[i in FR for i in iso])).to_csv(DATA / "economies.csv", index=False)
    print("economies", len(iso), "| fiscal reporters", " ".join(i for i in iso if i in FR), "| events", len(m))
    print("offsets among fiscal reporters", m[m.fiscal_reporter].groupby(m.rep - m.cal).size().to_dict(), "| obs", len(p), "usable growth", int((p.ok & p.g.notna()).sum()))


if __name__ == "__main__":
    main()
