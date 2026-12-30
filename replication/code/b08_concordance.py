"""Reusable calendar concordance for annual GDP, with evidence.

windows.csv : one row per source, economy and range of label years, with the
rule start=(month, day, year offset), end, evidence class and references.
period(iso, label) and label_of(iso, date) are imported by later steps.

Evidence classes
  Q  exact or near-exact match with independently aggregated quarterly GDP
  O  numerical match with officially published fiscal-year growth
  P  stated in World Bank documentation covering the label years
  C  calendar year (default rule; quarterly check where available)
  U  unresolved, not used
"""
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parents[1] / "data" / "windows.csv"
# iso3, source, first label, last label, start (month, day, offset), end (month, day, offset), class, evidence
J, S = (7, 1, -1), (10, 1, -1)
W = [
    ("AUS", "WDI 2026-12", 1962, 2025, J, (6, 30, 0), "Q", "IMF QNEA quarterly volumes, RMSE 0.000, labels 1962-2024; WDI printed editions 1999, 2001-2004, 2006-2017 (that of 1998 lists a calendar year); WDI metadata 2026"),
    ("BGD", "WDI 2026-12", 1980, 2025, J, (6, 30, 0), "P", "WDI printed editions 1998, 1999, 2001-2004, 2006-2017; South Asia Economic Focus Spring 2021 (PDF page 8); WDI metadata 2026"),
    ("FSM", "WDI 2026-12", 1996, 2025, S, (9, 30, 0), "O", "FSM FY2018 Economic Review, RMSE 0.02; WDI printed editions 2014-2017; WDI metadata 2026"),
    ("HTI", "WDI 2026-12", 1980, 2025, S, (9, 30, 0), "O", "IHSI Comptes economiques en 2020, Table 3, RMSE 0.000; WDI printed editions 1998, 1999, 2001-2004, 2006-2017; WDI metadata 2026"),
    ("IND", "WDI 2026-12", 1980, 2025, (4, 1, 0), (3, 31, 1), "Q", "IMF QNEA quarterly volumes, zero error in labels 2012-2021 and 2023-2024; WDI printed editions 1998, 1999, 2001-2004, 2006-2017; WDI metadata 2026"),
    ("IRN", "WDI 2026-12", 1980, 2025, (3, 21, 0), (3, 20, 1), "P", "WDI printed editions 1998, 1999, 2001-2004, 2006-2017; WDI metadata 2026"),
    ("MHL", "WDI 2026-12", 2005, 2025, S, (9, 30, 0), "O", "RMI Economic Review March 2024, RMSE 0.03; WDI printed editions 2014-2017; WDI metadata 2026"),
    ("MMR", "WDI 2026-12", 1980, 2025, (4, 1, 0), (3, 31, 1), "O", "World Tables 1980 note a; WDI printed editions 1998, 1999, 2001-2004, 2006-2017; Myanmar Economic Monitor June 2024 (PDF page 11, table note 'April-March fiscal year'), RMSE 0.03. Current metadata state September 30, which these sources contradict"),
    ("NPL", "WDI 2026-12", 1980, 2025, (7, 15, -1), (7, 14, 0), "P", "WDI printed editions 1998, 1999, 2001-2004, 2006-2017; South Asia Economic Focus Spring 2021 (PDF page 8); WDI metadata 2026"),
    ("PAK", "WDI 2026-12", 1980, 2025, J, (6, 30, 0), "Q", "IMF QNEA quarterly volumes after moving fiscal quarters to calendar quarters, RMSE 0.05, labels 2018-2024; WDI printed editions 1998, 1999, 2001-2004, 2006-2017; WDI metadata 2026"),
    ("PLW", "WDI 2026-12", 2001, 2025, S, (9, 30, 0), "P", "Palau FY2018 Economic Review; WDI printed editions 2014-2017; WDI metadata 2026"),
    ("PRI", "WDI 2026-12", 1980, 2025, J, (6, 30, 0), "O", "Puerto Rico Planning Board fiscal-year table 2015-2019, RMSE 0.001; Planning Board growth 1991-2003 in GAO-18-387, RMSE 0.003 (2.6 and 3.2 at the neighbouring labels); nominal GDP of fiscal 1985, 1990, 1995 and 2000 in ECLAC LC/MEX/L.646 equals the WDI level at the same label; WDI printed editions 2003, 2004, 2006-2017 (those of 1998, 1999, 2001 and 2002 list a calendar year); WDI metadata 2026"),
    ("TON", "WDI 2026-12", 1982, 2025, J, (6, 30, 0), "O", "Reserve Bank of Tonga Annual Report 2018-19 Figure 1; Tonga Development Bank project report 1989; WDI printed editions 2014-2017; WDI metadata 2026"),
    ("WSM", "WDI 2026-12", 1980, 1999, (1, 1, 0), (12, 31, 0), "C", "Series identical to the UN calendar-year series through 1994 and close to it to 1999; fiscal year ended 31 December before 1991 (World Bank report 1996)"),
    ("WSM", "WDI 2026-12", 2000, 2003, None, None, "U", "WDI values equal the WEO series from label 2000; the reporting year of 2000-2003 is not documented"),
    ("WSM", "WDI 2026-12", 2004, 2025, J, (6, 30, 0), "Q", "IMF QNEA quarterly volumes, RMSE 0.014, labels 2016-2023; WDI printed editions 2014-2017; WDI metadata 2026"),
    ("NZL", "WDI 2026-12", 1980, 2025, (4, 1, 0), (3, 31, 1), "Q", "OECD output-based quarterly volumes, RMSE 0.0005, labels 1990-2024 (calendar 0.58); WDI printed editions 1999, 2001-2004, 2006-2015 state a fiscal year ending March 31 (those of 1998, 2016 and 2017 list a calendar year); Auer (2026), BIS Working Paper 1402, p. 42, dates labels 1970-2025. Current metadata state calendar year, which these sources contradict"),
    ("NRU", "WDI 2026-12", 1980, 2025, None, None, "U", "Only the 2026 metadata name the reporting year"),
    ("EGY", "WDI 2026-12", 1980, 2025, J, (6, 30, 0), "Q", "IMF QNEA quarterly volumes, labels 2022-2023; WDI printed editions 1998, 1999, 2001, 2002, 2004, 2006-2017; WDI metadata 2026 (fiscal year for 1980 and after, calendar year for 1973-1979)"),
    ("ETH", "WDI 2026-12", 1980, 2025, (7, 8, -1), (7, 7, 0), "P", "WDI printed editions 1999, 2001-2004, 2006-2017 (that of 1998 lists a calendar year); WDI metadata 2026"),
    ("AFG", "WDI 2026-12", 2003, 2025, None, None, "U", "Editions disagree (calendar in 2002 and 2017, fiscal otherwise)"),
    ("UGA", "WDI 2026-12", 1991, 2025, J, (6, 30, 0), "P", "WDI printed editions 1998, 1999, 2001-2004, 2006-2017; WDI metadata 2026; quarterly test inconclusive (five years)"),
    ("SSD", "WDI 2026-12", 2008, 2025, J, (6, 30, 0), "P", "WDI metadata 2026 only"),
    # the same economy in other releases and databases
    ("AUS", "WDI 1991-09 to 2008-04", 1962, 2006, (7, 1, 0), (6, 30, 1), "Q", "Vintage window test, 24 archived releases: year to June of the following year fits best in 18, the window one quarter later in 6"),
    ("MUS", "WDI 2003-04 to 2009-10", 1982, 2008, J, (6, 30, 0), "P", "Thirteen archived releases: growth equals the mean of two adjacent calendar years (RMSE 0.46 against 1.65 for the calendar year); WDI printed editions 2004, 2006-2009. The release of December 2026 uses calendar years: Statistics Mauritius, National Accounts of Mauritius 2010, p. 12; RMSE 0.32 against the UN series"),
    ("AUS", "UN AMA 2026-12", 1971, 2024, (7, 1, 0), (6, 30, 1), "Q", "IMF QNEA quarterly volumes, RMSE 0.08"),
    ("AUS", "IMF WEO 2026-12", 1980, 2024, (1, 1, 0), (12, 31, 0), "Q", "IMF QNEA quarterly volumes, RMSE 0.22"),
    ("IND", "UN AMA 2026-12", 1990, 2024, (4, 1, 0), (3, 31, 1), "Q", "IMF QNEA quarterly volumes, RMSE 0.90 (labels 2007-2024); growth equals WDI in labels 1990-2019"),
    ("IND", "IMF WEO 2026-12", 1990, 2024, (4, 1, 0), (3, 31, 1), "Q", "IMF QNEA quarterly volumes, RMSE 0.78 (labels 2007-2024); growth equals WDI in labels 1990-2019"),
    ("IND", "PWT 11.0", 1990, 2023, (4, 1, 0), (3, 31, 1), "Q", "IMF QNEA quarterly volumes, RMSE 0.91 (labels 2007-2023); growth equals WDI in labels 1990-2019"),
    ("AUS", "PWT 11.0", 1962, 2023, (7, 1, 0), (6, 30, 1), "Q", "IMF QNEA quarterly volumes, RMSE 0.08 (labels 1962-2023); equals the UN series"),
    ("NZL", "UN AMA 2026-12", 1990, 2024, (4, 1, 0), (3, 31, 1), "Q", "OECD expenditure-based quarterly volumes, RMSE 0.07 (labels 1990-2024)"),
    ("NZL", "PWT 11.0", 1990, 2023, (4, 1, 0), (3, 31, 1), "Q", "OECD expenditure-based quarterly volumes, RMSE 0.28 (labels 1990-2023; calendar 0.82)"),
    ("NZL", "IMF WEO 2026-12", 1990, 2024, (1, 1, 0), (12, 31, 0), "Q", "OECD output-based quarterly volumes, RMSE 0.02 (labels 1990-2024)"),
    ("WSM", "UN AMA 2026-12", 2016, 2023, (1, 1, 0), (12, 31, 0), "Q", "IMF QNEA quarterly volumes, RMSE 0.00 (labels 2016-2023)"),
    ("WSM", "IMF WEO 2026-12", 2016, 2023, J, (6, 30, 0), "Q", "IMF QNEA quarterly volumes, RMSE 0.00 (labels 2016-2023)"),
]
MAIN = "WDI 2026-12"
FISCAL = {}
for r in W:
    if r[1] == MAIN:
        FISCAL.setdefault(r[0], []).append(r)


def rule(iso, label):
    """Return the window rule, 'CAL' for calendar economies, or None if unresolved."""
    if iso not in FISCAL:
        return "CAL"
    for r in FISCAL[iso]:
        if r[2] <= label <= r[3]:
            return None if r[4] is None else r
    return None


def period(iso, label):
    r = rule(iso, label)
    if r is None:
        return None
    if r == "CAL":
        return dt.date(label, 1, 1), dt.date(label, 12, 31)
    a, b = r[4], r[5]
    return dt.date(label + a[2], a[0], a[1]), dt.date(label + b[2], b[0], b[1])


CAL = (None, None, None, None, (1, 1, 0), (12, 31, 0)); DROP = {"NRU"}
# the fiscal-year rule of each fiscal reporter used in the analysis (the latest one where the rule changed)
FR = {i: [r for r in v if r[4] and r[4] != (1, 1, 0)][-1] for i, v in FISCAL.items() if i not in DROP and any(r[4] and r[4] != (1, 1, 0) for r in v)}


def window(r, L):
    """First and last day of label L under rule r."""
    return dt.date(L + r[4][2], *r[4][:2]), dt.date(L + r[5][2], *r[5][:2])


def under(r, d):
    """Label and share of the year left for date d under one window rule."""
    for L in (d.year, d.year + 1, d.year - 1):
        a, b = window(r, L)
        if a <= d <= b:
            return L, ((b - d).days + 1) / ((b - a).days + 1)
    raise ValueError(d)


def label_of(iso, d):
    """GDP label of the reporting period containing date d (None if unsupported)."""
    for lab in (d.year, d.year + 1, d.year - 1):
        p = period(iso, lab)
        if p and p[0] <= d <= p[1]:
            return lab
    return None


if __name__ == "__main__":
    f = lambda t: "" if t is None else f"{t[0]:02d}-{t[1]:02d}{t[2]:+d}" if t[2] else f"{t[0]:02d}-{t[1]:02d}"
    pd.DataFrame([dict(iso3=r[0], source=r[1], label_first=r[2], label_last=r[3], start_mmdd_offset=f(r[4]), end_mmdd_offset=f(r[5]), evidence_class=r[6], evidence=r[7]) for r in W]).to_csv(OUT, index=False)
    T = [("BGD", (2019, 11, 9), 2020), ("IND", (2019, 11, 9), 2019), ("BGD", (2020, 5, 20), 2020), ("IND", (2020, 5, 20), 2020), ("AUS", (2020, 6, 30), 2020), ("AUS", (2020, 7, 1), 2021), ("HTI", (2016, 10, 4), 2017),
         ("HTI", (2016, 9, 30), 2016), ("PRI", (2017, 9, 20), 2018), ("MMR", (2008, 5, 3), 2008), ("MMR", (2009, 3, 31), 2008), ("WSM", (1991, 12, 8), 1991), ("WSM", (2012, 12, 13), 2013), ("JPN", (2019, 12, 31), 2019), ("NZL", (2019, 1, 1), 2018)]
    for iso, d, want in T:
        got = label_of(iso, dt.date(*d)); assert got == want, (iso, d, got, want)
    # no gaps or overlaps inside each supported range
    for iso, rs in FISCAL.items():
        for r in rs:
            if r[4]:
                for y in range(r[2], r[3]):
                    a, b = period(iso, y), period(iso, y + 1); assert (b[0] - a[1]).days == 1, (iso, y, a, b)
    print("concordance rows", len(W), "| date tests passed", len(T), "| windows contiguous")
