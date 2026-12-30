"""Checks of the results and, when the manuscript folder sits next to the package, of the article.

1. Results: independent re-estimation of the main coefficients, transfer identity, published
   table reproduced, calendar tests, no empty cells in the tables.
2. Numbers in the text: each claim below is written with values computed from data/ and results/
   and must occur literally in main.tex. Numerals that no claim covers are listed.
3. LaTeX: braces, environments, math signs, table columns, files, labels, citations, references.
4. Figures: vector, grey, fonts embedded.

Exit code 1 if any check fails.
"""
import datetime as dt
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b08_concordance import FISCAL, FR, MAIN, W, label_of, period  # noqa: E402
from panelreg import DATA, PKG, RES, read  # noqa: E402

MAN = PKG.parent / "manuscript"; EV = RES / "evidence"; CODE = Path(__file__).resolve().parent; bad = []
ok = lambda c, m: None if c else bad.append(m)
r_ = lambda n: pd.read_csv(RES / f"{n}.csv", keep_default_na=False, na_values=[""])
ev = lambda n: pd.read_csv(EV / f"{n}.csv", keep_default_na=False, na_values=[""])
js = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
const = lambda f, pat: re.search(pat, (CODE / f).read_text(encoding="utf-8")).groups()
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split(); word = lambda k: WORDS[int(k)]

obs, evt, eco = read("obs.csv"), pd.read_csv(DATA / "events_labeled.csv", keep_default_na=False), read("economies.csv")
S = obs[obs.ok & obs.g.notna() & obs.t.between(1980, 2019)].sort_values(["iso3", "t"], ignore_index=True)
E64, RZ, SE = r_("main_estimates_P64"), r_("randomization_P64"), r_("sensitivity_P64")


# ---------------------------------------------------------------- 1. results
def results():
    # main coefficients again, from the event list, with explicit dummies and without the shared panel tools
    fy = S.fy.to_numpy(bool); D = np.hstack([pd.get_dummies(S.iso3).to_numpy(float), pd.get_dummies(S.t).to_numpy(float)[:, 1:]]); y = S.g.to_numpy(); worst = 0
    for x in ("P64", "D", "P34"):
        cal = evt.groupby(["iso3", "cal"])[x].sum(); rep = evt.groupby(["iso3", "rep"])[x].sum(); X = {}
        X["calendar"] = np.array([[cal.get((i, t - k), 0.0) for k in range(-2, 4)] for i, t in zip(S.iso3, S.t)]); X["reporting"] = np.where(fy[:, None], [[rep.get((i, t - k), 0.0) for k in range(-2, 4)] for i, t in zip(S.iso3, S.t)], X["calendar"])
        e = r_(f"main_estimates_{x}"); e = e[e.group == "pooled"]; B = {}
        for m, Z in X.items():
            A = np.hstack([Z, D]); b, *_ = np.linalg.lstsq(A, y, rcond=None); u = y - A @ b; inv = np.linalg.pinv(A.T @ A)[:6]; s = np.array([inv @ (A[g].T @ u[g]) for g in S.groupby("iso3").indices.values()]); G, n, K = len(s), len(y), np.linalg.matrix_rank(A)
            se = np.sqrt(np.diag(s.T @ s) * G / (G - 1) * (n - 1) / (n - K)); z = e[e.match == m].set_index("term").loc[[f"k={k}" for k in range(-2, 4)]]; B[m] = b[:6]; worst = max(worst, np.abs(b[:6] - z.b).max(), np.abs(se - z.se).max())
        Mc = X["calendar"] - D @ np.linalg.lstsq(D, X["calendar"], rcond=None)[0]; Gm = np.linalg.solve(Mc.T @ Mc, Mc.T @ X["reporting"]); z = e[e.match == "predicted calendar"].set_index("term").loc[[f"k={k}" for k in range(-2, 4)]].b
        worst = max(worst, np.abs(Gm @ B["reporting"] - z).max()); T = pd.read_csv(RES / f"transfer_pooled_{x}.csv", index_col=0).to_numpy(); worst = max(worst, np.abs(Gm - T).max())
    ok(worst < 1e-6, f"independent estimates differ by {worst:.2e}"); print(f"independent re-estimation of 18 coefficients, their errors and the transfer matrices per match: largest gap {worst:.1e}")
    p = r_("published_reproduction"); p = p[p.version.str.startswith("missing growth = 99")]; gap = max((p.published - p.reproduced).abs().max(), (p.published_se - p.reproduced_se).abs().max()); ok(len(p) == 48 and gap < 5.1e-4, "published table not reproduced"); print(f"published table: {len(p)} coefficient and error pairs, largest gap {gap:.5f} (printed to three decimals)")
    for iso, d, want in [("BGD", (2019, 11, 9), 2020), ("IND", (2020, 5, 20), 2020), ("AUS", (2020, 6, 30), 2020), ("AUS", (2020, 7, 1), 2021), ("HTI", (2016, 10, 4), 2017), ("PRI", (2017, 9, 20), 2018), ("MMR", (2009, 3, 31), 2008), ("NZL", (2019, 1, 1), 2018), ("JPN", (2019, 12, 31), 2019)]: ok(label_of(iso, dt.date(*d)) == want, f"calendar {iso} {d}")
    for i, rs in FISCAL.items():
        for r in rs:
            for L in range(r[2], r[3]) if r[4] else (): ok((period(i, L + 1)[0] - period(i, L)[1]).days == 1, f"gap in window {i} {L}")
    # World Bank rule: a year ending before 30 June takes the first calendar year, otherwise the second
    for i, r in FR.items(): ok((r[5][2] == 1) == (r[5][0] < 6 or (r[5][0] == 6 and r[5][1] < 30)), f"label rule {i}")
    print("calendar: date tests, contiguity and label rule checked for", len(FR), "fiscal reporters")
    for f in sorted((RES / "tables").glob("*.tex")): ok(not re.search(r"\bnan\b|\binf\b|None", f.read_text(encoding="utf-8")), f"missing value in {f.name}")


# ---------------------------------------------------------------- 2. numbers in the text
f = lambda x, d=2: f"{abs(x):.{d}f}" if abs(round(x, d)) == 0 else f"{x:.{d}f}"
s = lambda x, d=2: f"$-{abs(x):.{d}f}$" if round(x, d) < 0 else f(x, d)                    # signed, as typed in the text
p0 = lambda x: f"{100 * x:.0f}"
n_ = lambda x: f"{int(x):,}"


def claims():
    C = []; say = lambda t: C.append(t); F, T = js(RES / "sample_facts.json"), js(EV / "text_facts.json"); TS = js(RES / "transfer_summary.json")
    inc = r_("incidence").set_index(["group", "index"]); A, B = inc.loc[("all economies", "P64")], inc.loc[("fiscal reporters", "P64")]; tr = r_("transfer_subsamples").set_index(["sample", "index"]); t0 = lambda q, x="P64": tr.loc[(q, x)]
    e = lambda m, t, g="pooled", d=None: (E64 if d is None else r_(f"main_estimates_{d}")).set_index(["group", "match", "term"]).loc[(g, m, t)]; rz = lambda st, t, d="P64": r_(f"randomization_{d}").set_index(["statistic", "term"]).loc[(st, t)]; DF = "calendar - reporting"
    gr = lambda i, t: 100 * np.expm1(obs[(obs.iso3 == i) & (obs.t == t)].g.iloc[0] / 100); mo = r_("moved_events_P64"); w = mo.groupby("iso3").P64.agg(["sum", "size"]); sh = w["sum"] / w["sum"].sum(); nf = F["fiscal_economies"]; ne = F["economies"]
    al, fi = "All economies", "Fiscal reporters only"; R, K, DD = (e(m, "k=0") for m in ("reporting", "calendar", DF))
    # abstract and introduction
    ok(B.earlier == 0 and A.earlier == 0 and t0(fi).own_year_at_lag1 > .5, "direction of moved storms"); ok({r[4][0] for i, r in FR.items() if i in set(S.iso3[S.fy])} == {3, 4, 7, 10}, "starting months")
    say(f"We match tropical cyclones to GDP growth in {ne} economies over 1980--2019. Of these, {nf} report GDP for fiscal years")
    default = int(r_('coverage_summary').set_index('support').loc['default','economies'])
    nat0 = r_('default_evidence')
    covered = int((nat0.basis.eq("calendar") | nat0.bea_calendar).sum())
    say(f"We use the WDI calendar-year default for {default} economies.")
    say(f"National tables and agency documentation specify calendar years for {covered} of the {default},")
    say(f"accounting for {p0(A.share_exposure)} percent of exposure to hurricane-force winds.")
    h1, h3 = e(DF,"k=1"), e(DF,"sum0to3")
    say(f"In observed data for {ne} economies over {S.t.min()}--{S.t.max()}, calendar matching changes the estimated growth response to tropical cyclones at full exposure by {f(DD.b)} log points in the storm year, {s(h1.b)} the next year and {s(h3.b)} over four years.")
    ok(all(abs(v.b) < 1.96*v.se for v in (DD,h1,h3)), "zero within each pooled 95 percent interval")
    say("All three differences are consistent with zero.")
    say(f"With published growth, the pooled gap is {f(DD.b)} log points in the storm year, {s(h1.b)} a year later and {s(h3.b)} over years 0 to 3 (paired standard errors {f(DD.se)}, {f(h1.se)} and {f(h3.se)}).")
    val=evt[(evt.iso3=="WSM")&(evt.cal==1991)&(evt.name=="VAL")].P64.sum()
    denom=mo.P64.sum()/B.share_exposure
    say(f"Restricting the denominator to fiscal years raises the 64-knot share to {100*mo.P64.sum()/(denom-val):.1f} percent.")
    say(f"mostly a year later ({p0(t0(fi).own_year_at_lag1)} percent) under calendar matching.")
    say(f"The World Development Indicators (WDI) record a {f(-gr('PRI', 2017), 1)} percent fall in Puerto Rico's real GDP for 2017."); say(f"Maria falls in the year labelled 2018, when GDP fell by {f(-gr('PRI', 2018), 1)} percent."); say(f"Of these, {nf} report GDP for fiscal years that start in March, April, July or October.")
    say(f"When we match storms to GDP reporting periods, exposure of the entire population is associated with growth {f(-R.b)} log points lower in the storm year. Calendar matching gives a decline of {f(-K.b)} log points."); say(f"In the full sample, {n_(A.moved)} of {n_(A.events)} economy--storm pairs change year, accounting for {p0(A.share_exposure)} percent of exposure to hurricane-force winds.")
    a, b = t0(fi).own_year_at_lag0, t0(fi).own_year_at_lag1; say(f"Among fiscal reporters, {p0(B.share_exposure)} percent of exposure changes year, always to a later label. In fiscal years alone, a uniform immediate loss per unit of exposure would appear partly in the storm year ({p0(a)} percent) and mostly a year later ({p0(b)} percent) under calendar matching.")
    ok(.6 < sh["PRI"] < .667, "almost two thirds"); say(f"{word(w['size']['PRI']).capitalize()} hurricanes there account for almost two-thirds of the exposure that moves.")
    pr = r_("published_redated").set_index(["version", "sample", "term"]).sort_index(); V1, V2 = "missing growth = 99th percentile (as published)", "missing growth left missing"; q = pr.loc[(V1, "All", "storm")]; ok(.08 < abs(q.difference) / q.se_calendar < .12, "a tenth of a standard error"); say('The change in the current coefficient is about a tenth of its original standard error.')
    maria = evt[(evt.name == 'MARIA') & (evt.cal == 2017) & evt.iso3.isin(['PRI','VIR'])].set_index('iso3')
    d = dt.date.fromisoformat(maria.loc['PRI','date'])
    ok(maria.loc['VIR','date'] == d.isoformat(), "dates of peak exposure to Maria")
    pri, vir = (label_of(i, d) for i in ('PRI','VIR'))
    ok((pri,vir)==(maria.loc['PRI','rep'],maria.loc['VIR','rep']), "two GDP labels for Maria")
    say(f"Hurricane Maria crossed Puerto Rico on {d.day} September {d.year}. Puerto Rico's GDP year labelled {d.year} had ended {(d-period('PRI',d.year)[1]).days} days earlier.")
    say(f"For {d.day} September {d.year} the code returns {pri} for Puerto Rico and {vir} for the U.S. Virgin Islands.")
    # calendar
    cd = ev("calendar_documents"); z = cd[(cd.year == 2010) & (cd.basis == "CY") & (cd.fye != "12-31") & cd.fye.notna()]; ok({"CAN", "JPN", "THA", "USA"} <= set(z.iso3), "2010 examples"); say(f"In the 2010 printed edition, {z.iso3.nunique()} economies with budget years ending outside December reported national accounts by calendar year.")
    say(f"Table~\\ref{{tab:windows}} summarises the evidence for the {nf} fiscal reporters in our sample."); lb = r_("label_by_database").drop_duplicates(["iso3", "database"]).set_index(["iso3", "database"]); q = lb.loc[("AUS", "WDI")]; ok(q.best_k == -2, "AUS window")
    say(f"In Australia, years ending in June reproduce {n_(q.n)} annual growth rates with a root mean squared error (RMSE) of {f(q.rmse)} percentage points, compared with {f(q.rmse_calendar)} for calendar years."); q = lb.loc[("IND", "WDI")]; ok(q.best_k == 1, "IND window")
    qy = read("quarterly_years.csv"); z = qy[qy.iso3 == "IND"].merge(obs[obs.iso3 == "IND"][["t", "g"]], on="t").dropna(subset=["march", "g"]); L = sorted(z.t[(z.march - z.g).abs() < .05]); ok(L == [*range(2012, 2022), *range(2023, z.t.max() + 1)], f"India exact labels {L}")
    say(f"In India, April--March fits best, with an RMSE of {f(q.rmse)} compared with {f(q.rmse_calendar)} for calendar years.")
    om = ev("official_match"); doc = {i: (-1 if i == "MMR" else 0) for i in om.iso3.unique()}; hit = om[[doc[i] == k for i, k in zip(om.iso3, om["shift"])]].set_index("iso3").rmse; ok(om.loc[om.groupby("iso3").rmse.idxmin()].set_index("iso3")["shift"].to_dict() == doc, "official growth fits another label")
    q = om[om.iso3 == "TON"].set_index("shift").rmse; say(f"At the documented label, the RMSE against archived WDI releases is at most {f(hit.drop('TON').max())} for Haiti, the Marshall Islands, Micronesia, Myanmar and Puerto Rico. For Tonga it is {f(q[0])}, compared with {f(q[-1])} one label earlier and {f(q[1])} one label later.")
    Y = sorted(y for y in cd.year.unique() if y <= 2017); ok(Y == [1998, 1999, *range(2001, 2005), *range(2006, 2018)], "printed editions"); say(f"\\emph{{Printed editions.}} We examine {len(Y)} WDI volumes published between {Y[0]} and {Y[-1]}."); say("counts the volumes for 1998, 1999, 2001--2004 and 2006--2017")
    ed = cd[cd.year.isin(Y)].groupby(["iso3", "year"], as_index=False).first(); cy = lambda i: sorted(ed.year[(ed.iso3 == i) & (ed.basis == "CY")]); fe = lambda i, end: sorted(ed.year[(ed.iso3 == i) & (ed.basis == "FY") & (ed.fye == end)]); md = lambda r: f"{r[5][0]:02d}-{r[5][1]:02d}"
    fr = sorted(set(S.iso3[S.fy])); ok({i: cy(i) for i in fr if cy(i)} == dict(AUS=[1998], ETH=[1998], NZL=[1998, 2016, 2017], PRI=[1998, 1999, 2001, 2002]) and all(len(cy(i)) + len(fe(i, md(FR[i]))) == ed.year[ed.iso3 == i].nunique() for i in fr), "entries that contradict the calendar"); say('The 1998 edition lists calendar years for Australia, Ethiopia, New Zealand and Puerto Rico. Three later editions do the same for Puerto Rico.')
    for r in W:                                                                            # edition years named as evidence
        m = re.search(r"WDI printed editions ((?:\d{4}(?:-\d{4})?(?:, )?)+)", r[7]); z = sorted(y for a, b in re.findall(r"(\d{4})(?:-(\d{4}))?", m[1] if m else "") for y in range(int(a), int(b or a) + 1)); ok(not m or z == fe(r[0], md(r)), f"edition years named for {r[0]}, {r[1]}"); ok(m or not (r[1] == MAIN and r[0] in fr and r is FR[r[0]]), f"no edition named for {r[0]}")
        if r[1] == MAIN and r[4] and r[4] != (1, 1, 0): z = cd[(cd.year == 2026) & (cd.iso3 == r[0])]; ok(("WDI metadata 2026" in r[7]) == bool(((z.basis == "FY") & (z.fye == md(r))).any()), f"metadata named for {r[0]}")
        if r[1] in ("UN AMA 2026-12", "IMF WEO 2026-12", "PWT 11.0"): q = lb.loc[(r[0], {"UN": "UN", "IM": "WEO", "PW": "PWT"}[r[1][:2]])]; ok((r[2] >= q["first"] or "growth equals WDI in labels %d" % r[2] in r[7]) and r[3] <= q["last"], f"labels of {r[0]} in {r[1]} go beyond the test")
    q = lb.loc[("NZL", "WDI")]; ok(fe("NZL", "03-31") == [1999, *range(2001, 2005), *range(2006, 2016)], "NZL editions"); say('The editions of 1999, 2001--2004 and 2006--2015 give a 31 March year end. The 1998, 2016 and 2017 editions give calendar years.')
    say(f"Across {n_(q.n)} labels, however, WDI growth matches April--March growth with an RMSE of {f(q.rmse)}, compared with {f(q.rmse_calendar)} for calendar years."); ok(all(len(fe(i, md(FR[i]))) == len(Y) for i in ("MMR", "IND", "PAK", "HTI", "BGD", "IRN")), "unanimous editions"); say(f"All {len(Y)} editions and a World Bank report of June 2024 support April--March."); say(f"All {len(Y)} editions agree."); say(f"The 1980 \\emph{{World Tables}} and all {len(Y)} editions give the same period.")
    z = ev("vintage_window_test").set_index(["iso3", "version"]).loc[("AUS", 199804)]; ok(z.best == 2 and z.rmse < z.rmse_cal, "Australian release of April 1998"); say(f"The other {len(fe('AUS', '06-30'))} editions support June years.")
    z = ed[(ed.basis == "FY") & ed.iso3.isin(set(S.iso3) - set(fr))]; x = evt.groupby("iso3").P64.sum(); ok({i: sorted(g.year) for i, g in z.groupby("iso3")} == dict(MUS=[2004, *range(2006, 2010)], SWZ=[2003, 2004], TZA=[1998, 2001]) and set(z.fye) == {"06-30"} and x["MUS"] > 1 and x["SWZ"] == x["TZA"] == 0, "June years listed for calendar-year economies"); say(f"Older WDI volumes list June year ends for {word(z.iso3.nunique())} of the {ne - nf} economies (Mauritius, Eswatini and Tanzania)."); say('Some editions list June year ends, including 2004 and 2006--2009 for Mauritius, 2003 and 2004 for Eswatini, and 1998 and 2001 for Tanzania.')
    mr = ev("mus_release_test"); j = mr[mr.release.between(200304, 200910)]; ok((j.closer_to == "year to June").all() and (mr[~mr.release.isin(j.release)].closer_to == "calendar year").all(), "Mauritius releases"); say(f"The {len(j)} releases from April 2003 to October 2009 report growth for years ending in June."); say(f"In the {len(j)} WDI releases from April 2003 to October 2009, growth closely tracks the average of two adjacent calendar years. The median RMSE is {f(j.rmse_year_to_june.median())}, compared with {f(j.rmse_calendar_year.median())} for the calendar year."); a, b, c = T["mus_un_rmse"]; say(f"For 1980--2019, current WDI growth matches UN growth with an RMSE of {f(b)} at the same label, compared with {f(a)} and {f(c)} at the adjacent labels.")
    a, b, c = T["eth_1998_corr"]; ok(b > .9 and max(a, c) < .2, "Ethiopia, release of April 1998"); say(f"Growth in the April 1998 WDI release closely tracks current growth at the same label (correlation {f(b)}), indicating that the change in documentation left the dates of the series intact.")
    # Puerto Rico and series that jump
    pg = read("pri_growth.csv").set_index("fiscal_year"); d = (pg.wdi_pct - pg.planning_board_pct).abs().dropna(); hit = d < .01; ok(hit.loc[1991:2003].all() and list(d.index) == [*range(1991, 2017)], "Planning Board growth"); say('Growth rates from the Planning Board for fiscal years 1991 to 2003 agree with WDI rates at the same label to within 0.01 percentage points. Nominal GDP for fiscal years 1985, 1990, 1995 and 2000 also matches the WDI figure at the same label'); say(f"Its growth rates for fiscal years 1991 to 2016 (GAO-18-387, p.~61) agree with WDI growth at the same label to within 0.01 points in {hit.sum()} of the {len(d)} years."); ok(((pg.wdi_nominal_musd - pg.planning_board_nominal_musd).abs().loc[[1985, 1990, 1995, 2000]] < .051).all(), "Planning Board nominal GDP"); say('Nominal GDP for the fiscal year in a report by the UN Economic Commission for Latin America and the Caribbean (LC/MEX/L.646, Table 19) matches the WDI figure at the same label in 1985, 1990, 1995 and 2000.')
    z = ev("pri_label_test"); z = z[(z.release == "current") & z.measure.str.startswith("real")].set_index("label_minus_fiscal_year").rmse; say(f"For 1991--2003 the RMSE is {f(z[0])}, compared with {f(z[-1])} and {f(z[1])} at the adjacent labels."); say(f"The other {len(fe('PRI', '06-30'))} give a June year end.")
    z = pg.wdi_pct - pg.un_pct; ok(((pg.un_pct - pg.wdi_2013_07_pct).abs().loc[1980:1990] < .01).all() and (z.loc[1980:1990].abs() > .05).all(), "WDI and UN before 1991"); say(f"The gaps reach {f(z.loc[1980:1989].abs().max(), 1)} points before 1990 and {f(abs(z[1990]), 1)} points in 1990. A second discrepancy occurs in 2004, when WDI growth is {f(pg.wdi_pct[2004], 1)} percent and the Planning Board reports {f(pg.planning_board_pct[2004], 1)} percent."); x = lambda c: (1 + pg[c].loc[2004:2007] / 100).prod(); ok(abs(x("wdi_pct") - x("planning_board_pct")) < 2e-4 and (pg.wdi_pct < pg.planning_board_pct).loc[2005:2007].all(), "level regained in 2007")
    a, b = T["pri_1990_until_2013"], T["pri_1990_since_2018"]; ok(f(a[0], 1) == f(a[1], 1) == f(pg.un_pct[1990], 1) == f(pg.weo_pct[1990], 1) and f(b[0], 1) == f(b[1], 1) == f(pg.wdi_pct[1990], 1), "growth in label 1990"); say(f"The WDI report a {f(-pg.wdi_pct[1990], 1)} percent decline. The UN, the \\emph{{World Economic Outlook}} and every WDI release from 1997 to 2013 report a {f(pg.un_pct[1990], 1)} percent increase."); say(f"The UN series records a rise of {f(pg.un_pct[1990], 1)} percent.}}")
    z = S[S.g_un.notna()]; big = z[(z.g - z.g_un).abs() > 5]; x = evt.assign(L=evt.rep.where(evt.iso3.isin(fr), evt.cal)).groupby(["iso3", "L"]).P64.sum(); q = [(i, t) for i, t in zip(big.iso3, big.t) if x.get((i, t), 0) > .05]; ok(sorted(q) == [("PRI", 1990), ("TCA", 2017)], f"jumps in storm years {q}"); say(f"The UN reports growth for the same months for {n_(len(z))} observations. Its growth rate differs from the WDI rate by more than five log points in {len(big)} cases. In just {word(len(q))} of these years, winds of at least 64 knots reached more than 5 percent of the population."); say(f"We substitute UN growth for WDI growth in the {n_(len(z))} observations for which both cover the same months.")
    z = obs[(obs.iso3 == "TCA") & (obs.t == 2017)].iloc[0]; say(f"The WDI report growth of {f(100 * np.expm1(z.g / 100), 0)} percent and the UN a decline of {f(-100 * np.expm1(z.g_un / 100), 1)} percent.")
    say(f"We follow the WDI in treating the remaining {ne - nf} economies as calendar-year reporters."); qt = ev("quarterly_test"); o = qt[qt.best != 0]; ok(set(o.iso3) >= {"AUS", "IND", "NZL", "WSM"} and qt.n.min() >= 8, "quarterly test"); rest = o[~o.iso3.isin(["AUS", "IND", "NZL", "WSM"])]; ok(rest.rmse_best.min() > 1, "loose quarterly series")
    say(f"Of {len(qt)} economies with at least eight comparable years of quarterly data, {(qt.best == 0).sum()} fit the calendar year best. Four of the other {word(len(o))} are fiscal reporters (Australia, India, New Zealand and Samoa). For the remaining {word(len(rest))}, none of the windows closely reproduces annual growth."); ok(S[S.iso3 == "PLW"].t.min() == 2002, "Palau"); say('Palau enters in 2002.')
    ds = r_("database_moved_share").set_index(["iso3", "source"]).share_P34; ok(p0(ds["AUS", "UN AMA 2026-12"]) == p0(ds["AUS", "PWT 11.0"]), "AUS UN and PWT"); say(f"As Figure~\\ref{{fig:australia}} shows, matching by calendar year assigns {p0(ds['AUS', 'WDI 2026-12'])} percent of Australia's exposure to winds of at least 34 knots to the wrong GDP year under WDI labels. Under UN and Penn World Table labels, the share rises to {p0(ds['AUS', 'UN AMA 2026-12'])} percent.")
    z = evt[(evt.iso3 == "AUS") & evt.cal.between(1980, 2019)]; m = z.date.str[5:7].astype(int); ok(z.P34[m.isin([12, 1, 2, 3, 4])].sum() / z.P34.sum() > .8 and m.isin([12, 1, 2, 3, 4]).mean() > .8, "Australian season"); say("Most cyclones reach Australia between December and April")
    v = ev("vintage_window_test"); v = v[v.iso3 == "AUS"].set_index("version").best; a, b = v[(v.index >= 199109) & (v.index <= 200804)], v[v.index >= 200809]; ok(set(a) == {2, 3} and v.index[v.index > 200804].min() == 200809 and list(b.index[b != -2]) == [201004], "Australian releases")
    say(f"In the {len(a)} WDI releases from September 1991 to April 2008, the WDI label Australian fiscal years by the year in which they begin.\\footnote{{In 18 releases the best-fitting window ends in June of the following calendar year."); say(f"In the 24 WDI releases from September 1991 to April 2008, the WDI label Australian fiscal years by the year in which they begin.\\footnote{{In {(a == 2).sum()} releases the best-fitting window ends in June of the following calendar year. In {word((a == 3).sum())} it ends one quarter later.}} Since September 2008, all releases except that of April 2010 have used the year in which they end."); say('Since September 2008, all releases except that of April 2010 have used the year in which they end.')
    # data and inference
    say(f"The resulting data cover {n_(F['country_events'])} economy--storm pairs from {n_(F['storms'])} storms in {F['economies_with_events']} economies."); say(f"The sample comprises {n_(F['obs'])} observations on {ne} economies with labels from 1980 to 2019. Mean growth is {f(F['growth_mean'], 1)} log points and the standard deviation is {f(F['growth_sd'], 1)}. The {nf} fiscal reporters contribute {F['fiscal_obs']} fiscal-year observations.")
    vt, vh = const("c02_wind_exposure.py", r"VT, VH = ([\d.]+), ([\d.]+)"); say(f"We use the defaults in \\citet{{eberenz2021}}, a threshold of {vt} metres per second and a speed of {vh} metres per second at which half the value is lost."); a, b, c = const("e02_randomization.py", r"RING = \((\d+), (\d+)\); DRAWS = (\d+)"); say(f"For each basin, we shift the entire storm history by a random number of years on a cycle running from {a} through {b}."); say(f"We re-estimate the model and compare the observed estimate with {n_(int(c))} placebo estimates.")
    z = E64[E64.group.isin(["pooled", "fiscal"]) & E64.match.isin(["reporting", "calendar"]) & ~E64.term.isin(["sum0to1", "sum0to2"])]; say(f"Adding a second cluster dimension for label year \\citep{{cameron2011}} raises conventional standard errors by {100 * ((z.se_twoway / z.se).median() - 1):.0f} percent at the median.")
    # incidence and transfer
    say(f"Across the full sample, {n_(A.moved)} of {n_(A.events)} economy--storm pairs with 64-knot exposure change year when we match storms to the reporting period (Table~\\ref{{tab:incidence}}). They account for {f(100 * A.share_exposure, 1)} percent of exposure. Among fiscal reporters, {n_(B.moved)} of {n_(B.events)} pairs change year and account for {f(100 * B.share_exposure, 1)} percent of exposure."); a, b, c = F["days_after_close"]; say(f"All {n_(A.moved)} pairs move to a later label."); say(f"The GDP year assigned by the calendar match had closed between {a} and {c} days before the storm, with a median gap of {b:.0f} days.")
    big = lambda i: mo[(mo.iso3 == i) & (mo.P64 > .01)]; ok(len(big("TON")) == w["size"]["TON"] == 2 and w["size"]["WSM"] == 1 and p0(sh["TON"]) == p0(sh["WSM"]), "Tonga and Samoa"); say(f"Seven hurricanes in Puerto Rico account for {p0(sh['PRI'])} percent of the exposure that changes year. Two cyclones in Tonga account for {p0(sh['TON'])} percent and one in Samoa for another {p0(sh['WSM'])} percent.")
    say(f"The sample meets the first two conditions, with {n_(A.storms_moved)} storms in {word(A.economies_moved)} economies."); z = evt[evt.fiscal_reporter & evt.cal.between(1980, 2019)]; m = z.date.str[5:7].astype(int); ok(not (z.iso3.isin(["IND", "MMR"]) & (m <= 3)).any() and z.P64[z.iso3 == "NZL"].sum() == 0 and (z.rep[(z.iso3 == "NZL") & (m <= 3)] < z.cal[(z.iso3 == "NZL") & (m <= 3)]).all(), "April-March reporters")
    q, r = t0(al), t0(fi); say(f"In the full panel, {p0(q.own_year_at_lag0)} percent stays in the storm year and {p0(q.own_year_at_lag1)} percent appears one year later. For fiscal reporters alone, the shares are {p0(r.own_year_at_lag0)} and {p0(r.own_year_at_lag1)} percent. Fiscal-year observations supply just {p0(q.fiscal_variation)} percent of the variation in own-year 64-knot exposure.")
    om_, g00 = round(q.fiscal_variation, 2), round(r.own_year_at_lag0, 2); say(f"Substituting $\\omega={om_:.2f}$ and $\\Gamma^{{f}}_{{00}}={g00:.2f}$ into equation~\\eqref{{eq:pooled}} gives {1 - om_ * (1 - g00):.2f}, the full-panel value in the table."); ok(f(1 - om_ * (1 - g00)) == f(q.own_year_at_lag0), "dilution formula")
    say(f"The share that stays in the storm year is {p0(t0('Low and middle income').own_year_at_lag0)} percent among low- and middle-income economies and {p0(t0('Population below 1.5 million').own_year_at_lag0)} percent among economies with populations below 1.5 million."); say(f"In Latin America and the Caribbean, a region often studied separately \\citep{{hsiang2010, strobl2012}}, the share is {p0(t0('Latin America and Caribbean').own_year_at_lag0)} percent, largely because of Puerto Rico.")
    z = evt[evt.cal.between(1980, 2019) & evt.iso3.isin(eco.iso3[eco.region == "South Asia"])].groupby("iso3").P64.sum(); q = t0("South Asia"); ok(z["BGD"] / z.sum() > .5, "Bangladesh"); say(f"In South Asia it is just {p0(q.own_year_at_lag0)} percent. The regional sample contains {word(q.economies)} economies, and Bangladesh supplies most of the exposure.")
    q = t0(fi); say(f"For fiscal reporters, the reporting-period match shows growth falling by {f(-q.loss_true0)} points in the storm year and {f(-q.loss_true1)} in the next. The calendar match spreads the decline over three years, with falls of {f(-q.loss_cal0)}, {f(-q.loss_cal1)} and {f(-q.loss_cal2)} points."); q = t0(al); say(f"In the full panel, the same exercise gives declines of {f(-q.loss_true0)} and {f(-q.loss_true1)} points under the reporting-period match and {f(-q.loss_cal0)}, {f(-q.loss_cal1)} and {f(-q.loss_cal2)} under the calendar match.")
    z = evt[evt.cal.between(1980, 2019) & evt.iso3.isin(S.iso3) & ~evt.fiscal_reporter]; say(f"In calendar-year economies, an exposure-weighted average of only {p0(np.average(z.left_rep, weights=z.P64))} percent of the year remains when a storm strikes.")
    q = r_("transfer_un_labels").set_index(["labels", "index"]); a = q.share_of_variation_australia; ok(a.max() < .001 and f(q.own_year_at_lag0[("WDI", "P64")]) == f(t0(al).own_year_at_lag0), "UN labels"); say(f"Under UN labels, {p0(q.own_year_at_lag0['UN', 'P64'])} percent of an immediate response stays in the storm year in the global panel."); say("Cyclones reach a small share of Australia's population, so Australia contributes less than 0.1 percent of the variation in each exposure measure.")
    # estimates
    say(f"Under the reporting-period match, exposure of the entire population to hurricane-force winds is associated with growth {f(-R.b)} points lower in the storm year (clustered standard error {f(R.se)}). Under the calendar match the decline is {f(-K.b)} points. The difference, calculated before rounding, is {f(DD.b)} log points with a standard error of {f(DD.se)}. The largest difference at any single lag occurs at lag 1, where the estimates are {f(e('reporting', 'k=1').b)} and {f(e('calendar', 'k=1').b)}.")
    z = E64[(E64.group == "pooled") & (E64.match == DF) & E64.term.str.startswith("k=")].set_index("term").b.abs(); ok(z.idxmax() == "k=1", "largest single-lag gap"); say(f"At lag 0 the coefficients are {s(e('reporting', 'k=0', d='D').b, 1)} and {s(e('calendar', 'k=0', d='D').b, 1)} for the damage index and {s(e('reporting', 'k=0', d='P34').b)} and {s(e('calendar', 'k=0', d='P34').b)} for 34-knot exposure.")
    S3 = "sum0to3"; a, b, c = e("reporting", S3), e("calendar", S3), e("predicted calendar", S3); say(f"Over lags 0 to 3 the sum is {s(a.b)} under the reporting-period match and {s(b.b)} under the calendar match. The cumulative gap is {s(h3.b)} log points (paired standard error {f(h3.se)}). The rotation rank for the difference is {f(rz(DF, S3).p_basin)}."); ok(abs(c.b - a.b) < abs(b.b - a.b) and (c.b - a.b) * (b.b - a.b) < 0, "implied change of the sum")
    say(f"For the other exposure measures, the corresponding ranks are {f(rz(DF, S3, 'D').p_basin)} and {f(rz(DF, S3, 'P34').p_basin)}."); say(f"For the reporting-period estimate, the clustered $p$-value is {R.p:.3f}, the bootstrap $p$-value is {R.p_wild:.3f} and the rotation rank is {f(rz('reporting', 'k=0').p_basin)}.")
    sv = SE[(SE.group == "pooled") & (SE.term == "k=0")].set_index("variant"); say(f"The estimate varies from {s(sv.reporting['labels 1990-2019'])} for labels 1990--2019 to {s(sv.reporting['labels 1980-2024'])} for 1980--2024. Using UN growth gives {s(sv.reporting['+ UN growth'])} (Table~\\ref{{tab:sensitivity}})."); say(f"Across the variants in that table, the difference between matches at lag 0 stays between {s(sv.difference.min())} and {s(sv.difference.max())}.")
    ll = r_("level_loss_P64"); ll = ll[ll["sample"] == "all"].set_index("term"); a, b = ll.loc["reporting"], ll.loc["calendar"]; ok(f(a.se) == f(b.se) and max(a.b - 1.96 * a.se, b.b - 1.96 * b.se) < -1, "loss intervals"); say(f"The estimated loss is {f(-a.b)} percent of GDP under the reporting-period match and {f(-b.b)} percent under the calendar match. Both standard errors are {f(a.se)} (Appendix~\\ref{{app:fit}}).")
    def jgap(v=""):
        j=r_("jackknife_"+v+"P64")
        return j[(j.group=="fiscal")&(j.match==DF)].set_index("term")
    j1,j2,j3,j4,j5=map(jgap, ["","adjusted_","single_","adjusted_single_","without_PRI_"])
    for z1 in [j1,j2,j3,j4,j5]:
        ok((z1.se_jackknife>0).all(), "jackknife standard errors")
    def pair(z1,k="b"):
        return tuple(z1.loc[["k=0","k=1"],k])
    ok(np.allclose(pair(j1),[e(DF,k,"fiscal").b for k in ("k=0","k=1")]),"fiscal estimates unchanged")
    q1,q2=pair(j1)
    say(f"With published WDI growth, the gap is {s(q1)} in the storm year and {s(q2)} a year later.")
    q1,q2=pair(j2)
    say(f"Adjusting Puerto Rico's growth changes the gaps to {s(q1)} and {s(q2)}.")
    aa,bb=pair(j1,"se_jackknife")
    cc,dd=pair(j1,"se")
    ee,ff=pair(j2,"se_jackknife")
    say(f"The jackknife standard errors are {f(aa)} and {f(bb)} for the published series, compared with conventional clustered errors of {f(cc)} and {f(dd)}. For the adjusted series they are {f(ee)} and {f(ff)}.")
    aa,bb=pair(j3)
    cc,dd=pair(j4)
    ee,ff=pair(j5)
    say(f"Dropping just that observation changes the two gaps to {s(aa)} and {s(bb)} with published growth and to {s(cc)} and {s(dd)} with adjusted growth.")
    bb1, bb2=pair(j3,"se_jackknife")
    dd1, dd2=pair(j4,"se_jackknife")
    say(f"The jackknife standard errors are {f(bb1)} and {f(bb2)} with published growth and {f(dd1)} and {f(dd2)} with adjusted growth.")
    jj = r_("jackknife_P64").set_index(["group", "match", "term"])
    rr, cc1 = (jj.loc[("fiscal",m,"sum0to3")] for m in ["reporting","calendar"])
    say(f"With WDI growth the fiscal coefficients over years 0 to 3 sum to {f(rr.b)} (jackknife standard error {f(rr.se_jackknife)}) with reporting dates and {f(cc1.b)} ({f(cc1.se_jackknife)}) with calendar dates.")
    say(f"Omitting Puerto Rico altogether gives {s(ee)} and {s(ff)} under either series.")
    adj=r_("jackknife_adjusted_P64").set_index(["group","match","term"])
    say(f"Adjusting Puerto Rico's growth series changes the pooled gap to {s(adj.loc[('pooled',DF,'k=0'),'b'])}.")
    v = [x for x in SE.variant.unique() if x.startswith("+")]; say(f"We added the {word(len(v))} variants marked in the table after seeing the first estimates."); q = rz("reporting, fiscal", "k=0"); say(f"If a loss of {f(-R.b)} log points occurred only in the storm year, the separate fiscal weights imply gaps of $+{f(1.35*(1-r_('influence_P64').split_lag0.iloc[0]))}$ at lag 0 and {s(-1.35*r_('influence_P64').split_lag1.iloc[0])} at lag 1."); ok(q.q05 < R.b < q.q95, "full-panel effect within the placebo range")
    z = SE[(SE.group == "fiscal") & (SE.term == "cumulative") & ~SE.variant.str.startswith("leads")].set_index("variant").reporting; ok(z.idxmin() == "separate year effects for fiscal reporters", "lowest sum")
    at = r_("alignment_tests"); at = at[at.p.notna()]; en = pd.concat([r_(f"encompassing_rotation_{x}") for x in ("P64", "D", "P34")]).p_rotation; say(f"The clustered $p$-values fall as low as {at.p.min():.3f}, while the rotation ranks range from {f(en.min())} to {f(en.max())} (Table~\\ref{{tab:alignment}}).")
    of = r_("offset_scan"); z = max(abs(g.rss_split / g.rss_split[g.months == 0].iloc[0] - 1).max() for _, g in of.groupby("index")); ok(z < .001, "offset scan"); say("Shifting all fiscal periods by up to twelve months changes the residual sum of squares by less than 0.1 percent")
    # quarterly
    Q = r_("quarterly_constructed_years"); Q = Q[Q["index"] == "P64"].set_index(["reporting_year", "k"]); j0, j1, jm = (Q.loc[("june", k)] for k in (0, 1, -1)); say(f"The sample consists of {j0.n:.0f} annual observations on {j0.economies:.0f} economies for labels 1981 to 2019. Of these economies, {j0.exposed:.0f} experienced 64-knot winds.")
    qs = qy.dropna(); qs = qs[qs.t.between(1981, 2019)]; qs = qs[qs.groupby("iso3").t.transform("size") >= 8]; ok(set(qs.iso3) & set(FR) == {"AUS", "IND", "NZL"}, "fiscal reporters in the quarterly sample"); say('All except Australia, India and New Zealand normally report by calendar year.')
    say(f"When we assign storms to the quarters included in GDP, growth is {f(-j0.true_window)} points lower in the storm year and {f(j1.true_window)} points higher the next year. The calendar match shows growth {f(j0.calendar_match)} points higher in the storm year and {f(-j1.calendar_match)} points lower the next year.")
    z = evt[evt.iso3.isin(qs.iso3)]; z = z.merge(qs[["iso3","t"]], left_on=["iso3","cal"], right_on=["iso3","t"], validate="many_to_one"); m = z.date.str[5:7].astype(int); say(f"Storms between July and December account for {p0(z.P64[m >= 7].sum() / z.P64.sum())} percent of exposure in these economies. The calendar regression places {p0(j1.own_year_recorded_here)} percent of a storm-year response at lag 1."); ok(z.P64[m <= 3].sum() / z.P64.sum() < .02, "January to March")
    say(f"Its estimate at lag 0 largely reflects the coefficient for the year \\emph{{before}} the storm, {f(jm.true_window)}."); q = r_("quarterly_randomization").set_index("statistic").p_basin; say(f"The rotation rank for the storm-year coefficient under the correct match is {f(q['true window, lag 0'])}. For the differences between matches, the ranks are {f(q['difference, lag 0'])} at lag 0 and {f(q['difference, lag 1'])} at lag 1.")
    q = r_("quarterly_robustness"); ok((q.true_k0 < 0).all() and (q.diff_k0 > 0).all() and (q.diff_k1 < 0).all(), "quarterly signs"); say(f"All three signs persist when we omit each of the {q.variant.str.startswith('without').sum()} exposed economies in turn or extend the labels through 2024."); ok(q.variant.str.startswith('without').sum() == j0.exposed, "leave-one-out list, quarterly"); se_, ma = Q.loc[("september", 0)], Q.loc[("march", 0)]; ok(Q.xs(0, level="k").true_window.agg(["idxmin", "idxmax"]).tolist() == ["june", "september"], "range over years")
    say(f"Even with dates aligned, the storm-year coefficient ranges from {s(j0.true_window)} for June years to {f(se_.true_window)} for September years."); say(f"For years ending in September, the calendar match places {p0(se_.own_year_recorded_here)} percent of a storm-year response at lag 0 and {p0(Q.loc['september', 1].own_year_recorded_here)} percent at lag 1."); ok(abs(ma.difference) < .05 and ma.own_year_recorded_here > .99, "March years")
    q = r_("quarterly_path_randomization").set_index(["base", "quarter"]); a, b, c = (q.loc[("last quarter", k)] for k in (0, 1, 2)); say(f"Relative to the quarter before the storm, GDP is {f(-a.level, 1)} log points lower in the storm quarter and {f(-b.level, 1)} log points lower in the next."); say(f"The respective rotation ranks are {f(a.p_basin)}, {f(b.p_basin)} and {f(c.p_basin)}."); ok(abs(c.level) < .3, "back near its earlier level")
    h, i = (q.loc[("mean of four quarters", k)] for k in (0, 1)); say(f"Relative to the average of the four preceding quarters, the first two declines are {f(-h.level, 1)} and {f(-i.level, 1)} log points, with ranks of {f(h.p_basin)} and {f(i.p_basin)}."); say(f"Panel (b) uses {n_(int(a.n))} observations on {a.economies:.0f} economies, {a.exposed:.0f} with exposure."); a, b = const("e08_quarterly_robust.py", r"ring of storm years (\d+)-(\d+)"); say(f"The rotation ranks use 1,999 draws by basin on a cycle from {a} to {b}.}}")
    # published study
    P = read("published_panel.csv"); N = read("published_redated.csv"); rp = r_("published_reproduction"); q = pr.loc[(V1, "All", "storm")]; say(f"\\citet{{nguyen2026}} estimate how storms, floods, droughts, heatwaves and cold spells affect growth in {n_(q.countries)} economies over 1970--2023."); say(f"Across the full sample and two groups of economies, all {(rp.version == V1).sum()} coefficients and their standard errors agree with the archived tables to three decimal places."); say(f"These criteria select {len(N)} observations in {N.iso3.nunique()} economies.")
    u = pr.loc[(V1, "All", "L.storm")]; say(f"The storm coefficient moves from {s(q.calendar)} to {s(q.reporting)} and the coefficient on the first lag from {f(u.calendar)} to {f(u.reporting)}."); u = pr.loc[(V1, "EMDE", "storm")]; say(f"Among emerging and developing economies, the storm coefficient moves from {s(u.calendar)} to {s(u.reporting)} when we change the dates under the original rule."); tm = r_("published_transfer").set_index("sample"); RD = "Re-dated economies"
    say(f"For storms, the calendar match assigns {p0(tm.storm['All'])} percent of this response to the same year in the global panel. In the {N.iso3.nunique()} economies with date changes, it assigns {p0(tm.storm[RD])} percent to the same year and {p0(tm['L.storm'][RD])} percent to the next."); a, b = pr.loc[(V1, RD, "storm")], pr.loc[(V1, RD, "L.storm")]; say(f"For storms in this smaller sample, the impact coefficient moves from {s(a.calendar)} to {s(a.reporting)} and the coefficient at lag 1 from {f(b.calendar)} to {f(b.reporting)}.")
    a = pr.loc[(V2, "All", "storm")]; x = rp[(rp.version == V1) & (rp["sample"] == "All")].outcome_missing.iloc[0]; ok(x == P.g.isna().sum(), "missing growth"); say(f"In Stata the comparison used to impose the cap also holds for missing values, so {x} observations with missing GDP data enter the sample with growth at the 99th percentile."); say(f"Excluding rows with missing current or lagged growth changes the storm coefficient from {s(q.calendar)} to {s(a.calendar)} and leaves the effect of changing the dates about the same (lower panel of Table~\\ref{{tab:published}})."); ok(abs(a.calendar - q.calendar) > abs(q.difference) and abs(a.difference - q.difference) < .05, "fill against re-dating")
    # implications, appendix, notes
    wn = read("windows.csv"); say(f"The file \\texttt{{windows.csv}} documents WDI reporting periods for {wn[(wn.source == 'WDI 2026-12') & wn.start_mmdd_offset.notna()].iso3.nunique()} economies, {nf} of which enter the cyclone sample."); ok(nf==15, "fiscal reporter count")
    ok(TS["P64"]["cum_pooled"] > .99, "cumulative share"); say(f"Over lags 0 to 3, the calendar match recovers more than 99 percent of a storm-year response in the full panel and {p0(TS['P64']['cum_fiscal'])} percent for fiscal observations with separate slopes."); q = ev("pak_window_test").set_index("k"); say(f"After converting the quarter numbers to calendar dates, we reproduce WDI growth for labels 2018--2024 with an RMSE of {f(q.rmse[-2])} for years ending in June, compared with {f(q.rmse[0])} for calendar years."); ok((q["first"][-2], q["last"][-2], q.rmse.idxmin()) == (2018, 2024, -2), "Pakistan")
    say(f"US agencies report one-minute maximum wind speeds for {p0(T['share_wind_usa'])} percent of track points."); say(f"To fill the gaps, we regress the logarithm of the radius on wind speed and latitude using {n_(T['rmw_fit_n'])} track points from 2001 onwards ($R^2={f(T['rmw_fit_r2'])}$)."); ok(T["rmw_reported_since_2001"] > .8 and T["rmw_reported_before_2001"] < .01, "radius of maximum wind"); say(f"We use GeoNames populated places for the {T['geonames_economies_in_sample']} sample economies outside TCE-DAT.")
    x = ev("exposure_validation").economy_year; ok(len(x)==4 and x.min()>.60,"wind-field comparison"); say(f"``Matched'' uses the {n_(T['tcedat_matched'])} economy--storm pairs common to both sources.")
    x = r_("sensitivity_D"); x = x[(x.group == "pooled") & (x.term == "k=0")].set_index("variant").reporting; say(f"Dropping the five largest exposures changes the storm-year coefficient on the index from {s(x['baseline'], 1)} to {s(x['five largest exposures dropped'], 1)}."); z = evt[evt.cal.between(1980, 2019) & evt.iso3.isin(S.iso3)]; say(f"The highest value for a single storm in the sample is {f(z.D.max())}.")
    v = [x for x in SE.variant.unique() if x.startswith("without")]; ok(set(S.iso3[S.fy]) <= {x[-3:] for x in v}, "leave-one-out list"); say(f"The last two rows give ranges from {len(v)} regressions. We omit one economy at a time, covering the {nf} fiscal reporters and any other economy among the eight with the largest sum of squared exposure.")
    mg = r_("moved_event_growth"); say(f"The {len(mg)} largest reassigned events account for {p0(mg.P64.sum() / mo.P64.sum())} percent of moved exposure (Table~\\ref{{tab:moved}})."); g = mg.set_index("name")["g+0"]; ok(g["MARIA"] < 0 and g["GEORGES"] > 0 and g["HORTENSE"] > 0 and abs(100 * np.expm1(g["HUGO"] / 100) - pg.wdi_pct[1990]) < .01, "Puerto Rico hurricanes"); ok(mg.P64.min() >= mo[~mo.sid.isin(mg.sid)].P64.max(), "largest moved storms")
    a, b = ll.loc["calendar regressor, both entered"], ll.loc["reporting regressor, both entered"]; say(f"For 64-knot exposure the clustered $t$-ratios are {s(a.b / a.se, 1)} and {f(b.b / b.se, 1)}. The rotation ranks are {f(a.p_rotation)} and {f(b.p_rotation)}."); ok(min(r_(f"level_loss_{x}").query("sample == 'all' and term in ['calendar', 'reporting']").p_rotation.min() for x in ("P64", "D", "P34")) > .1, "loss p-values")
    say(f"The sample covers {n_(F['obs'])} observations on {ne} economies. Of the {n_(R.exposed)} economies with 64-knot exposure in the estimation window, {n_(e('reporting', 'k=0', 'fiscal').exposed)} have exposure in fiscal-year observations."); say(f"\\tablenotes{{The 64-knot sample comprises {j0.n:.0f} observations on {j0.economies:.0f} economies, {j0.exposed:.0f} with exposure, for labels 1981--2019."); say(f"We adjust at least one exposure period for {len(N)} observations."); d9 = const("e09_encompassing_rotation.py", r"DRAWS = (\d+)")[0]; say(f"``Rotation $R$'' compares the statistic with its distribution over {d9} rotations of the storm histories by basin.}}"); say(f"Brackets give rotation ranks from {d9} draws by basin.}}"); ok(int(d9)==999, "draws in the encompassing tests")

    # All five indices. Conditional weights and fitted growth coefficients are separate outputs.
    wh=r_("weather_display").set_index(["scope","index"])
    wp=r_("weather_plot").set_index(["index","lag"])
    cov=r_("weather_coverage").set_index(["sample","match","index"])
    ext=r_("weather_extremes").set_index(["sample","index","quantity"])
    comp=r_("weather_complete_windows").set_index(["scope","index"])
    ix=r_("published_index_check").set_index("index")
    a,b,c=(wh.loc[k] for k in ["all","affected","selected"])
    say(f"Allowing for the lags leaves {len(P):,} observations over {P.year.min()}--{P.year.max()}.")
    say(f"The smaller sample includes all {b.n.iloc[0]} observations for those economies")
    ht=wp.loc[("heat",0)]
    say(f"For heatwaves, the same-year weight falls from {p0(ht['all'])} percent globally to {p0(ht.affected)} percent in the smaller sample.")
    ok(p0(b.w1.drought)==p0(b.w1.cold),"drought/cold rounding")
    say(f"The next year picks up {p0(b.w1.heat)} percent for heatwaves and {p0(b.w1.drought)} percent each for droughts and cold spells.")
    say(f"Omitting one economy at a time leaves the same-year heatwave weight between {p0(ht['min'])} and {p0(ht['max'])} percent.")
    fl=cov.loc[(RD,"calendar","flood")]; fr=ext.loc[(RD,"flood","weight_lag0")]
    ok((fl.top_row,fr.min_without,fr.max_without)==("EGY 2019","EGY","MMR"),"flood support")
    say(f"Just {fl.nonzero_rows} of the {fl.rows} observations have positive calendar-year flood exposure.")
    say(f"Egypt in {fl.top_row[-4:]} alone accounts for {p0(fl.top_row_share)} percent of the variation in that index after we remove the other regressors.")
    say(f"The same-year weight is {p0(fr.full)} percent with all {fl.economies} economies, {p0(fr['min'])} percent without Egypt and {p0(fr['max'])} percent without Myanmar.")
    ok((abs(a.difference)/a.se_calendar).max()<.2,"global size of impact changes")
    say(f"The panels use {a.n.iloc[0]:,} and {b.n.iloc[0]} observations.")
    h,k=b.loc["heat"],b.loc["cold"]
    say(f"For heatwaves, the current-year coefficient changes sign, from {s(h.calendar)} to {s(h.reporting)}. The difference is {s(h.difference)} with a paired standard error of {f(h.se_difference)}.")
    say(f"For cold spells the difference is {s(k.difference)} with a standard error of {f(k.se_difference)}.")
    ok(ix.max_abs_gap.idxmax()=="heat" and ix.max_abs_gap.storm<2e-8,"archived calendar means")
    say(f"Across all five indices the largest discrepancy is {f(ix.max_abs_gap.max(),4)}, for heat.")
    late=N[N.isna().any(axis=1)]
    ok(set(late.iso3)=={'IND','IRN','MMR'} and (late.year==2023).all(),"truncated reporting periods")
    ok(abs(b.w0-comp.loc["affected"].w0).max()<.003,"incomplete periods")
    say(f"Restricting the comparison to the {len(N)-len(late)} observations for which we can change all three periods leaves the same-year heatwave weight at {p0(comp.loc[('selected','heat')].w0)} percent.")
    say(f"The next-year weight for heatwaves rises from {p0(b.w1.heat)} to {p0(c.w1.heat)} percent. For floods, the same-year weight falls to {p0(c.w0.flood)} percent.")
    ff=cov.loc[("Re-dated rows","calendar","flood")]
    say(f"Only {word(ff.nonzero_rows)} observations across {word(ff.nonzero_economies)} economies have positive calendar-year flood exposure in this sample.")
    say(f"Requiring observed growth in both the current and the previous year removes {P[['g','L.g']].isna().any(axis=1).sum()} observations in total.")

    mine=r_("weather_leave_one_out"); ml=mine[(mine.dropped=="MLI 1992") & (mine["index"]=="flood")].iloc[0]
    say(f"Omitting Mali in 1992 changes the calendar estimate from {s(a.calendar.flood)} to {s(ml.calendar)} and the reporting estimate from {s(a.reporting.flood)} to {s(ml.reporting)}.")
    eq=r_("weather_estimates").set_index(["version","sample","term"])
    say(f"gives an implied difference of {s(eq.loc[(V1,RD,'heat')].implied_difference)}.")
    say(f"Fitting only the {len(N)} selected observations puts {p0(c.w1.heat)} percent of the heatwave response at lag 1.")
    ok(abs(h.w1-.25)<.02,"quarter of assumed heat response")

    subs=cov.loc[("All","calendar")].redated_rows_share
    x=subs.drop("flood")
    ok(subs.flood<.001,"flood partial leverage")
    say(f"The {len(N)} observations selected for a change of dates account for only {p0(x.min())} to {p0(x.max())} percent of the residual variation in the storm, drought, heatwave and cold-spell indices. For floods the share is below 0.1 percent.")
    say(f"For {b.n.iloc[0]-len(N)} of them we leave the dates unchanged.")
    ok(("EGY",2019) not in set(zip(N.iso3,N.year)), "Egypt 2019 unadjusted")
    u=ext.loc[RD].xs('difference', level='quantity').sign_changes
    ok((u[['cold','heat']]==0).all() and (u[['storm','drought']]>0).all(),"direction across omissions")
    say(f"The observed difference of {f(h.difference)} has the opposite sign.")

    jack=ext.loc[RD].xs('difference',level='quantity').se_jackknife
    say(f"The jackknife standard errors for heatwaves and cold spells are {f(jack.heat)} and {f(jack.cold)}.")
    ok(fl.largest_row=="EGY 2019","flood maximum")
    entry=lambda t:t[t.iso3=="MMR"].set_index("year").flood
    cal,rep=entry(P),entry(N)
    year=1994
    ok(cal[year]>0 and abs(cal[year]-rep[year-1])<1e-7 and not rep[year] and not cal[year-1],"Myanmar dates")
    say(f"In Myanmar, for example, the flood index is positive in calendar year {year}. The exposure falls in the GDP year labelled {year-1}.")
    # Coverage, influence, residual projection, known loss and selection checks.
    inf = r_("influence_P64").set_index("variant")
    u, v, b0 = (inf.loc[k] for k in ("without PRI", "without TON", "baseline"))
    other = inf.loc[inf.index.str.startswith("without")].drop(["without PRI", "without TON"])
    say(f"Its next-year weight falls from {p0(b0.only_lag1)} to {p0(u.only_lag1)} percent when we omit Puerto Rico and rises to {p0(v.only_lag1)} percent when we omit Tonga.")
    say(f"The other {len(other)} omissions give weights from {100*other.only_lag1.min():.1f} to {100*other.only_lag1.max():.1f} percent.")
    say(f"The corresponding weights are {p0(b0.split_lag1)}, {p0(u.split_lag1)} and {p0(v.split_lag1)} percent.")
    say(f"Without Puerto Rico, the next-year weight falls to {p0(u.only_lag1)} percent.")
    ok(abs(j5.b["k=1"]-u.difference)<1e-8,"Puerto Rico omission check")
    t5 = inf.loc["five largest exposures dropped"]
    ok(abs(t5.difference-j3.b["k=1"])<.03,"one deletion vs five")
    z1=r_("exposure_scenarios").set_index("scenario")
    base,own,tce,irma,shift=[z1.loc[n] for n in ["baseline","own_matched","TCE_matched","exclude_Irma_PRI","joint_-1"]]
    ok(abs(base.all_share-A.share_exposure)<1e-8 and abs(base.lag1_all-b0.only_lag1)<1e-8,"two independent incidence and transfer calculations")
    say(f"links {100*tce.tce_coverage:.1f} percent of TCE-DAT exposure in the sample economies.")
    say(f"our field moves {100*own.all_share:.1f} percent of exposure overall and {100*own.fiscal_share:.1f} percent among fiscal reporters. TCE-DAT gives {100*tce.all_share:.1f} and {100*tce.fiscal_share:.1f} percent.")
    say(f"the fiscal next-year weights are {p0(own.lag1_all)} and {p0(tce.lag1_all)} percent respectively, falling to {p0(own.lag1_no_PRI)} and {p0(tce.lag1_no_PRI)} percent without Puerto Rico.")
    say(f"cuts the fiscal next-year weight from {p0(base.lag1_all)} to {p0(shift.lag1_all)} percent and from {p0(base.lag1_no_PRI)} to {p0(shift.lag1_no_PRI)} percent without Puerto Rico.")
    say(f"leaves a fiscal next-year weight of {p0(irma.lag1_all)} percent and a pooled storm-year gap of {f(irma.gap0_all)}.")
    rates=r_("storm_benchmarks").dropna(subset=["name"]).set_index("name")
    ok(len(rates)==6 and abs(rates.loc["EVAN","wdi_+0"]-rates.loc["EVAN","national_pct"])<1e-5,"Evan and added comparisons")
    rmse=r_("storm_rmse").set_index("iso3")
    ok((rmse["wdi_+0"]<rmse[["wdi_-1","wdi_+1"]].min(axis=1)).all(),"RMSE by label")
    ok(rmse.loc["WSM","pairs"]==9 and rmse.loc["WSM","wdi_+0"]<1.e-5,"Samoa annual growth")
    say(f"Tonga reports {rates.loc['WAKA','national_pct']:.1f} percent for Waka's year against {rates.loc['WAKA','wdi_+0']:.1f} in the WDI.")
    p = r_("influence_pooled_P64").set_index("term").loc["k=0"]
    say(f"Reallocating the fitted response raises the coefficient by {p.implied_difference:.3f} log points. Projecting the residuals on calendar exposure subtracts {-p.residual_offset:.3f}, leaving {p.actual_difference:.3f}.")
    cov = r_("coverage_summary").set_index("support")
    q, d1 = cov.loc["calendar best"], cov.loc["default"]
    say(f"Of these, {int(q.economies)} fit the calendar year best in the quarterly comparison. They account for {p0(q.share_calendar_P64)} percent")
    say(f"These {int(d1.economies)} account for {p0(d1.share_calendar_P64)} percent")
    z = r_("coverage_sensitivity").query("model=='pooled'").set_index(["sample","lag"])
    a0, a1 = z.loc["drop default",0], z.loc["calendar best and fiscal",0]
    say(f"The pooled storm-year gap rises to {f(a0.difference)} (standard error {f(a0.se_difference)}).")
    say(f"fiscal reporters raises it to {f(a1.difference)} ({f(a1.se_difference)}).")
    ton = r_("coverage_official").set_index("iso3").loc["TON"]
    say(f"at the documented label (RMSE {f(ton.rmse)}) and one year later ({f(ton.rmse_plus1)})")
    pulse = r_("pulse_P64")
    j = pulse[pulse.year_end=="june"].set_index("lag")
    say(f"In quarterly data for {int(Q.economies.iloc[0])} economies, we impose a loss lasting one quarter.")
    say(f"For years ending in June, we estimate a loss of {f(-j.reporting[0])} log points in the storm's reporting year at full exposure to hurricane-force winds. Calendar matching assigns {f(-j.calendar[0])} log points to the storm year and {f(-j.calendar[1])} to the next.")
    say(f"by {s(j.reporting[0])}, $+{f(j.reporting[1])}$ and {f(j.reporting[2])} log points.")
    say(f"giving {s(j.calendar[0])}, {s(j.calendar[1])} and $+{f(j.calendar[2])}$.")
    ok((pulse.calendar-pulse.implied).abs().max()<.02 and pulse.query("year_end=='march' and lag==0")["shift"].abs().max()<.01, "known loss")
    w = r_("weather_scenario").query("scenario=='all_windows'")
    say(f"The {w.eligible.iloc[0]} observations account for at most {100*w.share.max():.1f} percent of residual variation in each global index.")
    say(f"The largest absolute change in a current coefficient relative to its original standard error is {f((w.difference/w.se_calendar).abs().max())}, for drought.")
    screen = read("weather_screen.csv").set_index("iso3")
    coverage = r_("coverage_weather").set_index("iso3").sort_index()
    ok(screen.selected.equals(coverage.selected), "selected counts for all economies")
    ok(screen.n.equals(coverage.n), "economy-wide screen denominator")
    plw = screen.loc["PLW"]
    say(f"In Palau, {plw.below_0_05} of {plw.n} observations meet the economy-wide criterion, but only {word(plw.below_0_05_stable)} of the {plw.stable} with stable fiscal dates does.")
    say(f"{word(plw.selected).capitalize()} meet the looser observation criterion.")
    ok(set(screen.index[2*screen.below_0_05_stable < screen.stable])=={"FSM","PLW"}, "stable-only exclusions")
    st = r_("weather_scenario").query("scenario=='stable_denominator'")
    say(f"With {st.eligible.iloc[0]} adjustments, the largest shift in a current global coefficient is {f((st.difference/st.se_calendar).abs().max())} of its calendar-year standard error.")
    un = r_("default_un")
    say(f"or {p0(d1.share_all_P64)} percent of the full panel's.")
    say(f"We can compare {un.compared.sum()} of {un.rows.sum()} observations.")
    say(f"UN calendar-year growth agrees within 0.05 log points for observations accounting for {p0(un.matched_exposure.sum()/un.exposure.sum())} percent")
    ton = r_("tonga_labels")
    ok((ton.official_pct-ton["wdi_+0"]).abs().max()<1.e-6, "Tonga official labels")
    say(f"The latest national accounts reproduce WDI growth for all {word(len(ton))} labels from {ton.end_year.min()} to {ton.end_year.max()}")
    terms = r_("influence_pooled_P64").set_index("term")
    say(f"Applying both pooled regressions to these fitted values gives a storm-year gap of {s(terms.from_split_fit['k=0'])} and a cumulative gap of {s(terms.from_split_fit['sum0to3'])}.")
    nat = r_("default_evidence")
    un_docs = nat.basis.eq("calendar")
    say(f"identify calendar years for {un_docs.sum()} economies")
    ok(un_docs.iloc[:6].all(), "six most exposed national tables")
    docs = un_docs | nat.bea_calendar
    vir = r_("vir_growth").dropna()
    ok(len(vir)==10 and vir.abs_gap_log_points.max()<1.e-6, "BEA Virgin Islands growth")
    say(f"reproduces WDI growth for {vir.year.min()}--{vir.year.max()}")
    say(f"National tables and agency documentation specify calendar years for {docs.sum()} of the {len(nat)}, covering {p0(nat.share_default[docs].sum())} percent")
    ng = r_("national_growth").set_index(["iso3","year","source"])
    for iso, label in [("BMU",2016),("BMU",2019),("FJI",2016),("MAC",2017),("VUT",2015)]:
        v = ng.loc[iso,label,"MADT2025"]
        ok(v.abs_gap_pp < .01 and v.P64>.5, f"national check for {iso} {label}")
    say(f"Fiji's 2019 figures differ by {f(ng.loc[('FJI',2019,'MADT2025')].abs_gap_pp)} points.")
    for iso, rel in [("ATG","atg-2018"),("KNA","kna-gdp")]:
        v = ng.loc[iso,2017,rel]
        ok(f(v.pct)==f(v["wdi_+0"]), f"national rounding {iso}")
    say(f"The cumulative gap is {s(h3.b)} log points (paired standard error {f(h3.se)}).")
    say(f"Over four years the fitted response alone implies a change of $+{f(terms.implied_difference['sum0to3'])}$, opposite in sign to the observed gap.")
    sw = r_("weather_scenario").query("scenario=='screened'").set_index("index")
    say(f"The largest global change in a current coefficient is {f((sw.difference/sw.se_calendar).abs().max())} of its calendar-year standard error, rising to {f((w.difference/w.se_calendar).abs().max())}")
    say(f"This exploratory analysis adjusts exposure dates for {len(N)} observations in {N.iso3.nunique()} of the {P.iso3.nunique()} economies.")
    ok((sw.difference / sw.se_calendar).abs().max() < .2, "current-year shifts below one fifth")
    say("Each global estimate for the current year changes by less than a fifth of its original standard error.")
    ok({f(abs(v.difference/v.se_difference)) for v in (sw.loc["heat"],sw.loc["cold"])}=={"1.85"}, "paired heat and cold gaps")
    return C


def text(C, tex):
    one = lambda t: re.sub(r"\s+", " ", t); body = one(tex); mark = np.zeros(len(body), bool); miss = []
    for c in C:
        at = [m.start() for m in re.finditer(re.escape(one(c)), body)]
        if not at: miss.append(c)
        for a in at: mark[a:a + len(one(c))] = True
    for c in miss: bad.append("not in the text: " + c[:230])
    print(f"numbers in the text: {len(C)} claims computed from the results, {len(C) - len(miss)} found literally")
    a = body.index(r"\begin{abstract}"); left = []
    for m in re.finditer(r"(?<![\w\\.-])\d[\d,.]*\d|(?<![\w\\.-])\d", body):
        if m.start() > a and not mark[m.start()]:
            c = body[max(0, m.start() - 55):m.end() + 35]
            if re.match(r"\d+(-knot| knots|pt\}|\.\d+\\textwidth)", body[m.start():m.start() + 24]) or re.search(r"(width=|geq |tabcolsep\}\{|\^|_|--)$", body[:m.start()][-14:]): continue
            if not re.search(r"(ref|label|cite\w*|url|input|includegraphics|setlength|setstretch|cmidrule|vspace|hspace|setcounter)(\[[^]]*\])*\{[^}]*$", body[max(0, m.start() - 90):m.start()]): left.append(c)
    return left


# ---------------------------------------------------------------- 3. LaTeX
def latex(tex, bib):
    src = re.sub(r"(?<!\\)%.*", "", tex); T = {p.stem: p.read_text(encoding="utf-8") for p in (MAN / "tables").glob("*.tex")}
    for n, t in [("main.tex", src), ("refs.bib", re.sub(r"^%.*$", "", bib, flags=re.M)), *T.items()]:
        u = re.sub(r"\\[{}]", "", t); ok(u.count("{") == u.count("}"), f"braces in {n}: {u.count('{')} against {u.count('}')}"); x = sorted({c for c in t if ord(c) > 126}); ok(not x, f"non-ASCII characters in {n}: {x}")
    st = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", src):
        if m[1] == "begin": st.append(m[2])
        elif not st or st.pop() != m[2]: bad.append(f"environment {m[2]} closed out of order")
    ok(not st, f"open environments {st}")
    for q in re.split(r"\n\s*\n", src): ok(len(re.findall(r"(?<!\\)\$", q)) % 2 == 0, "odd number of $ in: " + q.strip()[:80])
    plain = re.sub(r"\\begin\{(equation|tabular)\}.*?\\end\{\1\}", " ", src, flags=re.S); plain = re.sub(r"(?<!\\)\$[^$]*\$", " MATH ", plain); plain = re.sub(r"\\(ref|eqref|label|cite\w*|url|input|includegraphics|bibliography\w*|usepackage|newcommand|setlength|captionsetup|documentclass)(\[[^]]*\])*\{[^}]*\}", " ", plain)
    ok(not re.search(r"(?<!\\)[_^#&]", plain[plain.find(r"\begin{document}"):]), "unescaped special character in text"); ok(not re.search(r'(?<!\\)"', plain), "straight double quote in text"); dup = re.findall(r"\b(\w+) \1\b", re.sub(r"\s+", " ", plain)); ok(not [d for d in dup if d.isalpha()], f"doubled words {dup}")
    for a, p in re.findall(r"\\(input|includegraphics)(?:\[[^]]*\])?\{([^}]+)\}", src): ok((MAN / (p + (".tex" if a == "input" else ".pdf"))).exists(), f"missing file {p}")
    lab = re.findall(r"\\label\{([^}]+)\}", src); ref = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", src)); ok(len(lab) == len(set(lab)), "duplicate labels"); ok(ref <= set(lab), f"undefined references {ref - set(lab)}"); ok(all(x in ref for x in lab if x[:4] in ("tab:", "fig:")), f"floats never mentioned {[x for x in lab if x[:4] in ('tab:', 'fig:') and x not in ref]}")
    key = re.findall(r"@\w+\{([^,\s]+),", bib); cit = {k.strip() for m in re.findall(r"\\cite\w*\*?(?:\[[^]]*\])*\{([^}]+)\}", src) for k in m.split(",")}; ok(cit <= set(key), f"citations without entry {cit - set(key)}"); ok(set(key) <= cit, f"entries never cited {sorted(set(key) - cit)}"); ok(len(key) == len(set(key)), "duplicate bibliography keys")
    ent = re.split(r"\n(?=@)", bib); num = sum(1 for x in ent if re.search(r"^\s*(doi|openalex)\s*=", x, re.M)); url = [re.match(r"@\w+\{([^,]+)", x)[1] for x in ent if x.startswith("@") and not re.search(r"^\s*(doi|openalex)\s*=", x, re.M)]; ok(all(re.search(r"^\s*url\s*=", x, re.M) for x in ent if x.startswith("@") and re.match(r"@\w+\{([^,]+)", x)[1] in url), "entry without identifier or address")
    for n, t in T.items():
        k = len(re.sub(r"[^lcr]", "", re.search(r"\\begin\{tabular\}\{([^}]*)\}", t)[1]))
        for row in re.findall(r"^(.*?)\\\\", t, re.M):
            c = sum(int(x) for x in re.findall(r"\\multicolumn\{(\d+)\}", row)) + sum(1 for x in re.split(r"(?<!\\)&", row) if r"\multicolumn" not in x); ok(c == k, f"{n}: {c} cells for {k} columns in {row[:60]}")
    ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", src, re.S)[1].replace(r"\noindent", "").strip(); ab = re.sub(r"\s+", " ", ab); ok(len(ab) <= 1920, f"abstract has {len(ab)} characters, arXiv allows 1920")
    print(f"LaTeX: {len(T)} table files, {len(set(lab))} labels, {len(cit)} works cited, {num} with DOI or OpenAlex number, official address only: {', '.join(url)} | abstract {len(ab)} characters, {len(ab.split())} words")
    widths(src, T)


def widths(src, T):
    """Approximate natural width of each table in Computer Modern against the text width of 469.75 pt."""
    try:
        import matplotlib
        from matplotlib.ft2font import FT2Font
        from matplotlib import font_manager  # noqa: F401
    except ImportError:
        return print("table widths not checked, matplotlib missing")
    ft = FT2Font(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "cmr10.ttf")); out = []

    def w(c, pt):
        c = re.sub(r"\\multicolumn\{\d+\}\{\w+\}\{(.*)\}$", r"\1", c.strip()); c = re.sub(r"\\textit\{([^}]*)\}|\\quad", lambda m: m[1] or "MM", c); c = re.sub(r"\$|\\[a-zA-Z]+|[{}^]", "", c).replace("--", "n").replace("\\%", "%").strip(); ft.set_size(100, 72); ft.set_text(c, 0); return ft.get_width_height()[0] / 64 / 100 * pt * {8: 1.0625, 9: 1.028}.get(pt, 1)          # small design sizes are wider
    for env in re.findall(r"\\begin\{table\}.*?\\end\{table\}", src, re.S):
        m = re.search(r"\\input\{tables/([^}]+)\}", env)
        if not m: continue
        pt = 8 if r"\scriptsize" in env else 9 if re.search(r"\\footnotesize\s*\\setlength", env) else 10; sep = float((re.search(r"\\tabcolsep\}\{([\d.]+)pt", env) or [0, "6"])[1]); t = T[m[1]]; k = len(re.sub(r"[^lcr]", "", re.search(r"\\begin\{tabular\}\{([^}]*)\}", t)[1])); col = np.zeros(k); span = []
        for row in re.findall(r"^(.*?)\\\\", t, re.M):
            j = 0
            for c in re.split(r"(?<!\\)&", re.sub(r"^\s*(\\addlinespace(\[[^]]*\])?|\\midrule|\\toprule)", "", row)):
                q = re.search(r"\\multicolumn\{(\d+)\}", c); q = int(q[1]) if q else 1
                if q == 1: col[j] = max(col[j], w(c, pt))
                else: span.append((j, q, w(c, pt)))
                j += q
        for j, q, x in span: col[j:j + q] += max(0, x - col[j:j + q].sum() - 2 * sep * (q - 1)) / q
        out.append((m[1], col.sum() + 2 * sep * k)); ok(out[-1][1] < 469.75, f"{m[1]} is about {out[-1][1]:.0f} pt wide")
    print("table widths in pt (469.75 available):", ", ".join(f"{a[4:]} {b:.0f}" for a, b in out))


# ---------------------------------------------------------------- 4. figures
def figures():
    for p in sorted((RES / "figures").glob("*.pdf")):
        b = p.read_bytes(); S_ = []
        for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", b, re.S):
            try: S_.append(zlib.decompress(m[1]))
            except zlib.error: pass
        c = b"\n".join(x for x in S_ if re.search(rb"[\d.]+ [\d.]+ (m|l)\s", x)); t = [tuple(float(v) for v in m[1].split()) for m in re.finditer(rb"((?:[\d.]+\s+){3})(?:rg|RG)\b", c)]
        # A named tiling pattern (e.g. /H1 scn) has its own checked colour stream.
        ok(re.search(rb"[\d.]+ [gG]\s", c) and all(max(v) - min(v) < 1e-6 for v in t) and not re.search(rb"(?<![\w/.-])[\d.]+\s+(k|K|sc|SC|scn|SCN)\s", c), f"{p.name} is not grey"); ok(b"/Subtype /Image" not in b and b"/FontFile" in b, f"{p.name}: bitmap or font not embedded")
    print("figures:", len(list((RES / "figures").glob("*.pdf"))), "vector files, grey, fonts embedded")


if __name__ == "__main__":
    results(); figures(); C = claims()
    if (MAN / "main.tex").exists():
        tex, bib = ((MAN / n).read_text(encoding="utf-8") for n in ("main.tex", "refs.bib")); left = text(C, tex); latex(tex, bib)
        for d, e in (("tables", "tex"), ("figures", "pdf")):
            for p in (RES / d).glob(f"*.{e}"): ok((MAN / d / p.name).exists() and (MAN / d / p.name).read_bytes() == p.read_bytes(), f"manuscript copy of {p.name} differs")
        print(f"\nnumerals not tied to a claim ({len(left)}), for reading:"); print("\n".join("  ... " + x for x in left))
    else: print("manuscript folder not found; text checks skipped,", len(C), "claims computed")
    print("\nFAILED:" if bad else "\nall checks passed"); print("\n".join("  - " + x for x in bad)); sys.exit(bool(bad))
