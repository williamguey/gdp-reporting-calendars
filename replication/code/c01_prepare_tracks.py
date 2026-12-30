"""Prepare tracks and exposure points.

tracks.pkl : IBTrACS main tracks from season 1974 (label year 1980 with five lags
             needs storms from 1974), 1-minute wind (kt), pressure, radius of
             maximum wind (reported or imputed).
points.pkl : exposure points = TCE-DAT 0.1 degree cells (2015 population) plus
             GeoNames populated places for WDI economies missing from TCE-DAT.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pycountry

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW, fetch  # noqa: E402
from gdpio import wdi  # noqa: E402

OUT = RAW / "derived"
TENMIN = {"tokyo", "reunion", "bom", "nadi", "wellington"}


def tracks():
    use = ["SID", "SEASON", "BASIN", "NAME", "ISO_TIME", "NATURE", "LAT", "LON", "WMO_WIND", "WMO_PRES", "WMO_AGENCY",
           "TRACK_TYPE", "USA_WIND", "USA_PRES", "USA_RMW", "TOKYO_WIND", "TOKYO_PRES", "CMA_WIND", "CMA_PRES",
           "NEWDELHI_WIND", "NEWDELHI_PRES", "REUNION_WIND", "REUNION_PRES", "BOM_WIND", "BOM_PRES", "NADI_WIND",
           "NADI_PRES", "WELLINGTON_WIND", "WELLINGTON_PRES"]
    d = pd.read_csv(RAW / "ibtracs_all_v04r01" / "ibtracs.ALL.list.v04r01.csv", usecols=use, skiprows=[1],
                    keep_default_na=False, na_values=[" ", ""], low_memory=False)
    d["SEASON"] = pd.to_numeric(d.SEASON, errors="coerce")
    d = d[(d.SEASON >= 1974) & d.TRACK_TYPE.str.strip().isin(["main", "PROVISIONAL", "provisional"])].copy()
    for c in use:
        if c.endswith(("WIND", "PRES", "RMW")) or c in ("LAT", "LON"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in use:                       # some agencies code missing wind as -1 or 0
        if c.endswith(("WIND", "PRES", "RMW")):
            d.loc[d[c] <= 0, c] = np.nan
    d["time"] = pd.to_datetime(d.ISO_TIME)
    v = d.USA_WIND.copy(); src = pd.Series(np.where(v.notna(), "usa", ""), index=d.index)
    factor = d.WMO_AGENCY.astype(str).str.lower().map(lambda a: 1 / 0.88 if a in TENMIN else 1.0)
    fill = [(d.WMO_WIND * factor, "wmo"), (d.TOKYO_WIND / .88, "tokyo"), (d.CMA_WIND, "cma"), (d.NEWDELHI_WIND, "newdelhi"),
            (d.REUNION_WIND / .88, "reunion"), (d.BOM_WIND / .88, "bom"), (d.NADI_WIND / .88, "nadi"), (d.WELLINGTON_WIND / .88, "wellington")]
    for s, n in fill:
        m = v.isna() & s.notna(); v[m] = s[m]; src[m] = n
    p = d.USA_PRES.copy()
    for c in ["WMO_PRES", "TOKYO_PRES", "CMA_PRES", "NEWDELHI_PRES", "REUNION_PRES", "BOM_PRES", "NADI_PRES", "WELLINGTON_PRES"]:
        p = p.fillna(d[c])
    t = pd.DataFrame(dict(sid=d.SID, season=d.SEASON.astype(int), basin=d.BASIN, name=d.NAME, time=d.time, lat=d.LAT, lon=d.LON,
                          v=v, p=p, rmw=d.USA_RMW, src=src, nature=d.NATURE)).sort_values(["sid", "time"])
    t["lon"] = (t.lon + 180) % 360 - 180
    g = t.groupby("sid")
    for c in ("v", "p", "rmw"):   # interpolate gaps of up to 12 hours inside a track
        t[c] = g[c].transform(lambda s: s.interpolate(limit=4, limit_area="inside"))
    t = t[t.v.notna()].copy()
    fit = t[t.rmw.between(3, 150) & (t.v >= 34) & (t.season >= 2001)]
    X = np.column_stack([np.ones(len(fit)), fit.v, fit.lat.abs()])
    b, *_ = np.linalg.lstsq(X, np.log(fit.rmw), rcond=None)
    r2 = 1 - ((np.log(fit.rmw) - X @ b) ** 2).sum() / ((np.log(fit.rmw) - np.log(fit.rmw).mean()) ** 2).sum()
    print(f"RMW fit ln(nm) = {b[0]:.3f} + {b[1]:.5f} v_kt + {b[2]:.5f} |lat|, n={len(fit)}, R2={r2:.2f}")
    imp = np.exp(b[0] + b[1] * t.v + b[2] * t.lat.abs())
    t["rmw_reported"] = t.rmw.between(3, 150)
    t["rmw"] = np.where(t.rmw_reported, t.rmw, imp).clip(5, 100)
    # pressure from wind where missing (fit on observed pairs)
    ob = t[t.p.between(860, 1015) & (t.v >= 25)]
    c = np.polyfit(ob.v, ob.p, 2); t["p"] = t.p.fillna(pd.Series(np.polyval(c, t.v), index=t.index)).clip(870, 1012)
    t = t.reset_index(drop=True); t.to_pickle(OUT / "tracks.pkl")
    print("track rows", len(t), "storms", t.sid.nunique(), "seasons", t.season.min(), t.season.max(), "last time", t.time.max())
    print("wind source share", t.src.value_counts(normalize=True).round(3).to_dict(), "| RMW reported share", round(t.rmw_reported.mean(), 2))
    s = t[t.v >= 34]; facts = dict(track_points=len(t), share_wind_usa=float((t.src == "usa").mean()), rmw_fit_n=len(fit), rmw_fit_r2=float(r2), rmw_reported_since_2001=float(s.rmw_reported[s.season >= 2001].mean()), rmw_reported_before_2001=float(s.rmw_reported[s.season < 2001].mean()))
    (OUT / "track_facts.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")     # quoted in the text, collected by b11
    return b


def points():
    cells = pd.read_csv(OUT / "cells_2015.csv", keep_default_na=False)
    a = pd.DataFrame(dict(iso3=cells.ISO, lat=cells.la / 100, lon=cells.lo / 100, w=pd.to_numeric(cells["pop"]), kind="tcedat"))
    pop = wdi("SP.POP.TOTL"); pop = pop[pop.year == 2015].set_index("iso3").value
    g = wdi("NY.GDP.MKTP.KD.ZG"); have = set(g.iso3); iso = {c.alpha_2: c.alpha_3 for c in pycountry.countries}
    z = fetch("https://download.geonames.org/export/dump/cities500.zip", "geonames_cities500", "cities500.zip", note="GeoNames cities500", quiet=True)
    raw = zipfile.ZipFile(z).read("cities500.txt")
    n = pd.read_csv(io.BytesIO(raw), sep="\t", header=None, quoting=3, keep_default_na=False,
                    usecols=[1, 4, 5, 8, 14], names=["place", "lat", "lon", "iso2", "pop"], dtype={8: str})
    n["iso3"] = n.iso2.map(iso); n["pop"] = pd.to_numeric(n["pop"])
    miss = sorted(c for c in have & set(n.iso3.dropna()) if c not in set(a.iso3) and c in pop.index)
    m = n[n.iso3.isin(miss) & (n["pop"] > 0)]
    b = pd.DataFrame(dict(iso3=m.iso3, lat=m.lat, lon=m.lon, w=m["pop"], kind="geonames"))
    tot = a.groupby("iso3").w.sum(); natl = pop.reindex(tot.index)
    natl = natl.fillna(tot).clip(lower=tot)          # national population, never below gridded sum
    a["w"] = a.w / a.iso3.map(natl)
    b["w"] = b.w / b.groupby("iso3").w.transform("sum")
    P = pd.concat([a, b], ignore_index=True); P.to_pickle(OUT / "points.pkl")
    print("TCE-DAT economies", a.iso3.nunique(), "| added from GeoNames:", len(miss), "economies,", len(b), "places")
    print("TCE list:", " ".join(sorted(a.iso3.unique())))
    s = P.groupby("iso3").w.agg(["sum", "size"])
    print(s.loc[[c for c in "AUS BGD FSM HTI IND MHL MMR NPL NRU PAK PLW PRI TON WSM NZL IRN FJI VUT DMA PHL JPN USA MEX".split() if c in s.index]].round(3).T.to_string())


if __name__ == "__main__":
    tracks(); points()
