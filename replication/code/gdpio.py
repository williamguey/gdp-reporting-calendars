"""Readers for the downloaded GDP files (WDI API, WDI vintages, IMF SDMX)."""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW  # noqa: E402


def wdi(ind: str) -> pd.DataFrame:
    """Long table iso3, year, value for one WDI indicator (economies and aggregates)."""
    j = json.loads((RAW / f"wdi_api_{ind}" / f"{ind}.json").read_text(encoding="utf-8-sig"))
    r = [(d["countryiso3code"], int(d["date"]), d["value"]) for d in j[1] if d["value"] is not None]
    out = pd.DataFrame(r, columns=["iso3", "year", "value"])
    out.attrs["lastupdated"] = j[0].get("lastupdated")
    return out[out.iso3 != ""]


def wdi_growth() -> pd.DataFrame:
    """Growth in 100 x log points from WDI annual percentage growth."""
    d = wdi("NY.GDP.MKTP.KD.ZG")
    d["g"] = 100 * np.log1p(d.value / 100)
    # the API returns years in descending order; positional shifts need ascending
    return d[["iso3", "year", "g"]].sort_values(["iso3", "year"], ignore_index=True)


def unama() -> pd.DataFrame:
    """UN National Accounts Main Aggregates, GDP at constant 2020 USD, log growth."""
    import pycountry
    x = pd.read_excel(RAW / "un_ama_file6" / "file6.xlsx", header=2)
    x = x[x.IndicatorName.astype(str).str.strip().eq("Gross Domestic Product (GDP)")]
    yrs = [c for c in x.columns if str(c).replace(".0", "").isdigit()]
    x = x.melt(id_vars=["CountryID", "Country"], value_vars=yrs, var_name="year", value_name="v")
    x["year"] = x.year.astype(float).astype(int)
    x["v"] = pd.to_numeric(x.v, errors="coerce")
    num = {c.numeric: c.alpha_3 for c in pycountry.countries}
    x["iso3"] = x.CountryID.astype(int).astype(str).str.zfill(3).map(num)
    x = x.dropna(subset=["iso3", "v"]).sort_values(["iso3", "year"])
    x["g"] = 100 * x.groupby("iso3").v.transform(lambda s: np.log(s.where(s > 0)).diff())
    return x[["iso3", "year", "g"]].dropna().reset_index(drop=True)


def weo() -> pd.DataFrame:
    d = sdmx(RAW / "imf_weo" / "weo_ngdp_rpch.xml")
    d["year"] = d.period.str[:4].astype(int)
    d["g"] = 100 * np.log1p(d.value / 100)
    return d.rename(columns={"COUNTRY": "iso3"})[["iso3", "year", "g"]].sort_values(["iso3", "year"], ignore_index=True)


def vintages(iso: str) -> pd.DataFrame:
    p = RAW / "wdi_vintages" / iso / f"{iso}_NY.GDP.MKTP.KN.json"
    j = json.loads(p.read_text(encoding="utf-8-sig"))
    r = []
    for d in j["source"]["data"]:
        if d["value"] is None:
            continue
        v = {x["concept"]: x["id"] for x in d["variable"]}
        r.append((iso, int(v["Version"]), int(v["Time"].replace("YR", "")), float(d["value"])))
    return pd.DataFrame(r, columns=["iso3", "version", "year", "value"])


def sdmx(path: Path) -> pd.DataFrame:
    """Structure-specific SDMX 2.1: one row per observation with series attributes."""
    rows = []
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag.split("}")[-1] != "Series":
            continue
        a = dict(el.attrib)
        for o in el:
            if o.tag.split("}")[-1] == "Obs" and o.attrib.get("OBS_VALUE") not in (None, "", "NaN"):
                rows.append({**a, "period": o.attrib["TIME_PERIOD"], "value": float(o.attrib["OBS_VALUE"])})
        el.clear()
    return pd.DataFrame(rows)


def qnea() -> pd.DataFrame:
    cache = RAW / "derived" / "qnea.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    d = sdmx(RAW / "imf_qnea" / "qnea_b1gq_volume.xml")
    d = d[d.TYPE_OF_TRANSFORMATION == "XDC"].copy()
    d["year"] = d.period.str[:4].astype(int)
    d["q"] = d.period.str[-1].astype(int)
    d = d.rename(columns={"COUNTRY": "iso3", "S_ADJUSTMENT": "sa"})
    d["t"] = d.year * 4 + d.q - 1
    d.to_pickle(cache)
    return d
