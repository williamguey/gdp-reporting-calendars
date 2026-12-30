"""Shared data access. Apply the same inclusion rule as d02_incidence.py."""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from journal import ROOT as REF
from b08_concordance import FISCAL, W as WINDOWS, label_of, period, rule, under, window  # noqa: E402,F401
from panelreg import DATA, RES, load, names, sample  # noqa: E402,F401

MAIN = "WDI 2026-12"
SHORT = {"VIR": "U.S. Virgin Islands", "PRI": "Puerto Rico", "FSM": "Micronesia", "MHL": "Marshall Islands", "IRN": "Iran", "BHS": "Bahamas", "DOM": "Dominican Republic",
         "TCA": "Turks and Caicos", "KNA": "St. Kitts and Nevis", "VCT": "St. Vincent", "LCA": "St. Lucia", "ATG": "Antigua and Barbuda"}


def read(path):
    """CSV with NA kept as a string (basin code) and only empty cells missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def events():
    return read(DATA / "events_labeled.csv")


def panel():
    """Estimation sample: 3,291 economy-years, 92 economies, labels 1980 to 2019."""
    _, O = load()
    return sample(O)


def scope(e=None, d=None):
    """Pairs whose calendar or reporting label is a sample observation; moved if the labels differ there.

    A pair of a fiscal reporter does not count as moved while the economy still reported calendar years
    (Samoa before 2000)."""
    e = events() if e is None else e; d = panel() if d is None else d
    key = set(zip(d.iso3, d.t)); cal_regime = set(zip(d.iso3[~d.fy], d.t[~d.fy]))
    a = [(i, c) in key for i, c in zip(e.iso3, e.cal)]; b = [(i, r) in key and s for i, r, s in zip(e.iso3, e.rep, e.supported)]
    z = e[np.array(a) | np.array(b)].copy(); reg = np.array([(i, c) in cal_regime for i, c in zip(z.iso3, z.cal)])
    z["moved"] = (z.rep != z.cal) & z.fiscal_reporter & ~reg; z["cal_regime"] = reg
    z["month"] = z.date.str[5:7].astype(int); z["day"] = [dt.date.fromisoformat(x) for x in z.date]
    return z


def econ_names():
    n = names(); n.update(SHORT)
    return n


def tracks():
    t = read(REF / "data" / "maps" / "tracks.csv"); t["time"] = pd.to_datetime(t.ISO_TIME)
    return t


def coasts():
    return json.load(open(REF / "data" / "maps" / "coasts.json"))


def provenance():
    return json.load(open(REF / "data" / "maps" / "provenance.json"))


def days_after_close(iso, day, cal):
    """Days between the end of the reporting year labelled with the storm's calendar year and the storm."""
    return (day - period(iso, cal)[1]).days


def key_facts():
    """Headline numbers recomputed from data, used in notes and checked in tests."""
    m = scope(); z = m[m.P64 > 0]; v = z[z.moved]; zf = z[z.fiscal_reporter]
    by = v.groupby("iso3").P64.sum() / v.P64.sum()
    return dict(pairs=len(z), moved=len(v), storms=int(v.sid.nunique()), economies=int(v.iso3.nunique()), share_all=float(v.P64.sum() / z.P64.sum()),
                fiscal_pairs=len(zf), share_fiscal=float(v.P64.sum() / zf.P64.sum()), pri_share=float(by["PRI"]), total_all=float(z.P64.sum()),
                total_fiscal=float(zf.P64.sum()), total_moved=float(v.P64.sum()), cal_pairs=int((~z.fiscal_reporter).sum()), cal_economies=int(z.iso3[~z.fiscal_reporter].nunique()))
