"""LaTeX table bodies (booktabs). Reads data/ and results/ only; writes results/tables/*.tex and,
when the manuscript folder sits next to the package, copies them there."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b08_concordance import FISCAL  # noqa: E402
from panelreg import PKG, RES, names, read  # noqa: E402

OUT = RES / "tables"; OUT.mkdir(exist_ok=True); MAN = PKG.parent / "manuscript"
r_ = lambda n: pd.read_csv(RES / f"{n}.csv", keep_default_na=False, na_values=[""])
NAME = names()
LAB = {"P64": "64-knot exposure", "D": "Damage index", "P34": "34-knot exposure"}


def num(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = f"{x:.{d}f}"; s = s.replace("-", "") if float(s) == 0 else s
    return s.replace("-", "$-$")


par = lambda s, d=2: "" if np.isnan(s) else f"({s:.{d}f})"
pct = lambda x, d=1: num(100 * x, d)
pv = lambda p: r"[$<$0.01]" if p < .005 else f"[{p:.2f}]"


def write(name, cols, head, rows):
    """rows: list of cell lists, or a raw string such as \\midrule."""
    L = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule", *head, "\\midrule"]
    L += [x if isinstance(x, str) else " & ".join(str(c) for c in x) + r" \\" for x in rows]; L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n"); print("table", name, len(rows))
    if MAN.exists():
        (MAN / "tables").mkdir(exist_ok=True); shutil.copyfile(OUT / f"{name}.tex", MAN / "tables" / f"{name}.tex")


def windows():
    o = r_("published_gdp_labels"); obs = read("obs.csv"); doc = pd.read_csv(RES / "evidence" / "calendar_documents.csv"); q = r_("label_by_database"); q = q[q.database == "WDI"].drop_duplicates("iso3").set_index("iso3"); pk = pd.read_csv(RES / "evidence" / "pak_window_test.csv").set_index("k").loc[-2]; q.loc["PAK", ["rmse", "n"]] = [pk.rmse, pk.n]; m = r_("coverage_official").set_index("iso3")
    span = {(1, 1): "Jan $L$ -- Dec $L$", (7, 1): "Jul $L-1$ -- Jun $L$", (10, 1): "Oct $L-1$ -- Sep $L$", (4, 1): "Apr $L$ -- Mar $L+1$", (3, 21): "21 Mar $L$ -- 20 Mar $L+1$", (7, 8): "8 Jul $L-1$ -- 7 Jul $L$"}; rows = []; T = []
    for i, rs in FISCAL.items():
        d = obs[(obs.iso3 == i) & obs.ok & obs.fy & obs.g.notna() & obs.t.between(1980, 2019)]
        if not len(d): continue
        r = [x for x in rs if x[4] and x[4] != (1, 1, 0)][-1]; k = doc[(doc.iso3 == i) & doc.year.between(1998, 2017)].groupby("year").agg(fye=("fye", "first"), basis=("basis", "first")); end = f"{r[5][0]:02d}-{r[5][1]:02d}"; ok = int(((k.fye == end) & (k.basis == "FY")).sum())
        now = doc[(doc.iso3 == i) & (doc.year == 2026)].iloc[0]; cur = "yes" if now.fye == end and now.basis == "FY" else ("no: calendar year" if now.basis == "CY" else "no: year to Sep")
        T.append(((r[4][2], r[4][0], NAME[i]), [NAME[i], f"{d.t.min()}--{d.t.max()}", span[r[4][:2]], f"{num(q.rmse[i])} ({q.n[i]:.0f})" if i in q.index and q.rmse[i] < 1 else "--", f"{num(m.rmse[i])} ({m.n[i]})" if i in m.index else "--", f"{ok} of {len(k)}", cur]))
    rows = [x for _, x in sorted(T, key=lambda z: (-z[0][0], z[0][1], z[0][2]))]
    write("tab_windows", "lllcccl", [r"& Labels & & \multicolumn{2}{c}{RMSE (years compared)} & Printed & Metadata \\ \cmidrule(lr){4-5}", r"Economy & used & Label $L$ covers & quarterly & official & editions & 2026 \\"], rows)


def databases():
    t = r_("label_by_database"); s = r_("database_moved_share"); rows = []
    W = {-2: "Jul $L-1$ -- Jun $L$", 0: "Jan $L$ -- Dec $L$", 1: "Apr $L$ -- Mar $L+1$", 2: "Jul $L$ -- Jun $L+1$"}; src = {"WDI": "WDI 2026-12", "UN": "UN AMA 2026-12", "WEO": "IMF WEO 2026-12", "PWT": "PWT 11.0"}; full = {"WDI": "WDI", "UN": "UN main aggregates", "WEO": "World Economic Outlook", "PWT": "Penn World Table 11.0"}
    for i in ("AUS", "NZL", "WSM", "IND"):
        z = t[(t.iso3 == i) & t.database.isin(src)]; z = z.loc[z.groupby("database").rmse.idxmin()].set_index("database")
        for j, d in enumerate([d for d in src if d in z.index]):
            q = z.loc[d]; mv = s[(s.iso3 == i) & (s.source == src[d])].share_P34.iloc[0]; rows.append([NAME[i] if j == 0 else "", full[d], W[q.best_k], f"{q['first']}--{q['last']}", num(q.rmse), num(q.rmse_calendar), num(100 * mv, 0)])
        if i != "IND": rows.append(r"\addlinespace")
    write("tab_databases", "lllcccc", [r"& & & Labels & \multicolumn{2}{c}{RMSE} & Exposure \\ \cmidrule(lr){5-6}", r"Economy & Database & Label $L$ covers & tested & best window & calendar & moved, \% \\"], rows)


def incidence():
    t = r_("incidence"); rows = []
    for g, lab in (("all economies", "All economies (92)"), ("fiscal reporters", "Fiscal reporters (15)")):
        rows.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{lab}}}}} \\")
        for x in ("P64", "D", "P34"):
            z = t[(t.group == g) & (t["index"] == x)].iloc[0]; rows.append([LAB[x], f"{z.events:,}", z.moved, z.economies_moved, pct(z.share_events), pct(z.share_exposure), z.later, z.earlier])
        if g[0] == "a": rows.append(r"\addlinespace")
    write("tab_incidence", "lccccccc", [r"& & \multicolumn{4}{c}{Label differs from storm year} & \multicolumn{2}{c}{Direction} \\ \cmidrule(lr){3-6}\cmidrule(lr){7-8}", r"Index & Events & events & economies & \% of events & \% of exposure & later & earlier \\"], rows)


def transfer():
    t = r_("transfer_subsamples"); rows = []
    for s in t["sample"].unique():
        z = t[t["sample"] == s].set_index("index"); a = z.loc["P64"]; rows.append([s, a.economies, a.fiscal_economies, *(num(z.loc[x, c]) for x in ("P64", "D", "P34") for c in ("fiscal_variation", "own_year_at_lag0", "own_year_at_lag1"))])
    write("tab_transfer", "lccccccccccc", [r"& \multicolumn{2}{c}{Economies} & \multicolumn{3}{c}{64-knot exposure} & \multicolumn{3}{c}{Damage index} & \multicolumn{3}{c}{34-knot exposure} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
          r"Sample & all & fiscal & $\omega$ & lag 0 & lag 1 & $\omega$ & lag 0 & lag 1 & $\omega$ & lag 0 & lag 1 \\"], rows)


TERMS = [("k=-2", "$-2$"), ("k=-1", "$-1$"), ("k=0", "0"), ("k=1", "1"), ("k=2", "2"), ("k=3", "3"), ("sum0to3", "Sum, 0 to 3")]


def hurricane_table(name):
    v = [r_(f"jackknife_{k}P64").set_index(["group","match","term"]) for k in ("","adjusted_")]
    rows = []
    for t, lab in TERMS:
        if t=="sum0to3":
            rows.append(r"\addlinespace")
        a,b=[lab],[""]
        for g,version in (("pooled",0),("fiscal",0),("fiscal",1)):
            for m in ["reporting","calendar","calendar - reporting"]:
                z=v[version].loc[g,m,t]
                a.append(num(z.b,2))
                b.append(par(z.se if g=="pooled" else z.se_jackknife,2))
        rows.extend([a,b])
    write(name,"lccccccccc",[
        r"&\multicolumn{3}{c}{All, WDI}&\multicolumn{3}{c}{Fiscal, WDI}&\multicolumn{3}{c}{Fiscal, adjusted}\\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Lag $k$ & Rep. & Cal. & Gap & Rep. & Cal. & Gap & Rep. & Cal. & Gap \\"],rows)


def main_table(x, name, d=2):
    if x=="P64":
        return hurricane_table(name)
    e = r_(f"main_estimates_{x}"); q = r_(f"randomization_{x}"); rows = []; get = lambda g, m: e[(e.group == g) & (e.match == m)].set_index("term"); S = {}
    for g, tag in (("pooled", ""), ("fiscal", ", fiscal")): S[g] = [get(g, m) for m in ("reporting", "calendar", "predicted calendar", "calendar - reporting")] + [q[q.statistic == s + tag].set_index("term") for s in ("reporting", "calendar - reporting")]
    for t, lab in TERMS:
        if t == "sum0to3": rows.append(r"\addlinespace")
        a, b, c = [lab], [""], []
        for g in ("pooled", "fiscal"):
            r, k, p, f, pr, pf = S[g]; a += [num(r.b[t], d), num(k.b[t], d), num(p.b[t], d), num(f.b[t], d)]; b += [par(r.se[t], d), par(k.se[t], d), "", par(f.se[t], d)]; c += [pv(pr.p_basin[t]), "", "", pv(pf.p_basin[t])]
        rows += [a, b, ["", *c]]
    write(name, "lcccccccc", [r"& \multicolumn{4}{c}{All economies} & \multicolumn{4}{c}{Fiscal reporters} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}", r"Lag $k$ & Reporting & Calendar & Implied & Difference & Reporting & Calendar & Implied & Difference \\"], rows)


def quarterly():
    t = r_("quarterly_constructed_years"); t = t[t["index"] == "P64"]; rows = []
    for y, lab in (("june", "Year to June"), ("september", "Year to September"), ("march", "Year to March"), ("calendar", "Calendar year")):
        z = t[t.reporting_year == y].set_index("k"); rows.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{lab}}}}} \\")
        for k in (-1, 0, 1):
            a = z.loc[k]; rows += [[f"\\quad {num(k, 0)}", num(a.true_window), num(a.calendar_match), num(a.predicted_calendar), num(a.difference), num(a.own_year_recorded_here)], ["", par(a.se_true), par(a.se_calendar), "", par(a.se_difference) if a.se_difference > 1e-9 else "", ""]]
        if y != "calendar": rows.append(r"\addlinespace")
    write("tab_quarterly", "lccccc", [r"& Reporting & Calendar & & & Own-year effect \\", r"Lag $k$ & match & match & Implied & Difference & recorded here \\"], rows)


def published():
    t = r_("published_redated"); m = r_("published_transfer").set_index("sample"); rows = []
    for v, lab in (("missing growth = 99th percentile (as published)", "Published treatment of missing growth"), ("missing growth left missing", "Missing growth left missing")):
        rows.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{lab}}}}} \\")
        for s, sl in (("All", "All"), ("EMDE", "Emerging and developing"), ("Re-dated economies", "Re-dated economies")):
            z = t[(t.version == v) & (t["sample"] == s)].set_index("term")
            for j, k in enumerate(("storm", "L.storm", "L2.storm")):
                a = z.loc[k]; rows.append([sl if j == 0 else (f"\\quad $n={a.n:,}$" if j == 1 else ""), j, num(a.calendar), par(a.se_calendar), num(a.reporting), par(a.se_reporting), num(a.difference), par(a.se_difference)])
            if s[0] != "R": rows.append(r"\addlinespace[2pt]")
        if v[-1] == ")": rows.append(r"\addlinespace")
    write("tab_published", "lcrlrlrl", [r"Sample & Lag & \multicolumn{2}{c}{Calendar match} & \multicolumn{2}{c}{Reporting match} & \multicolumn{2}{c}{Difference} \\"], rows)


def moved():
    t = r_("moved_event_growth"); mo = r_("moved_events_P64").set_index(["iso3", "sid"]); rows = []; M = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    t[["g-1", "g+0", "g+1"]] = 100 * np.expm1(t[["g-1", "g+0", "g+1"]] / 100)          # percent, as published, instead of log changes
    for a in t.itertuples():
        g = t.loc[a.Index]; n = a.name.title().replace("Unnamed", "unnamed"); d = a.date; rows.append([NAME[a.iso3], n, f"{int(d[8:])} {M[int(d[5:7]) - 1]} {d[:4]}", a.rep, int(mo.loc[(a.iso3, a.sid), "days_after_close"]), num(a.left_rep), num(a.P64), num(g["g-1"], 1), num(g["g+0"], 1) + ("$^{a}$" if (a.iso3, a.rep) == ("PRI", 1990) else ""), num(g["g+1"], 1)])
    write("tab_moved", "llrccccccc", [r"& & Local & GDP & Days since & Share of & 64-knot & \multicolumn{3}{c}{GDP growth, \%, in label} \\ \cmidrule(lr){8-10}", r"Economy & Storm & date & label & close & year left & exposure & storm year & GDP label & next \\"], rows)


def sensitivity():
    t = r_("sensitivity_P64"); rows = []; V = [v for v in t.variant.unique() if not v.startswith("without")]; nice = lambda v: {"baseline": "Baseline, labels 1980--2019", "growth winsorized 1/99": "Growth winsorized", "labels 1980-2024": "Labels 1980--2024", "labels 1990-2019": "Labels 1990--2019", "+ labels 1980-2024 without 2020-2022": "The same, no 2020--2022$^{a}$", "+ economy trends": "Economy-specific trends$^{a}$", "separate year effects for fiscal reporters": "Year effects by group", "five largest exposures dropped": "Without five largest exposures", "Puerto Rico 2004 dropped": "Without Puerto Rico 2004", "+ Puerto Rico corrected": "Puerto Rico series corrected$^{a}$", "+ UN growth": "UN growth rates$^{a}$", "leads 1, lags 0-2": "One lead, lags 0--2", "leads 2, lags 0-5": "Two leads, lags 0--5"}.get(v, v[0].upper() + v[1:])
    for v in V:
        c = []
        for g in ("pooled", "fiscal"):
            z = t[(t.variant == v) & (t.group == g)].set_index("term"); c += [num(z.reporting[k]) for k in ("k=0", "k=1")] + [f"{num(z.difference[k])} {par(z.se_difference[k])}" for k in ("k=0", "k=1")]
        rows.append([nice(v), *c])
    rows.append(r"\addlinespace"); L = t[t.variant.str.startswith("without")]
    for lab, f in (("One economy out, minimum", "min"), ("One economy out, maximum", "max")):
        c = []
        for g in ("pooled", "fiscal"):
            z = L[L.group == g].groupby("term")[["reporting", "difference"]].agg(f); c += [num(z.reporting[k]) for k in ("k=0", "k=1")] + [num(z.difference[k]) for k in ("k=0", "k=1")]
        rows.append([lab, *c])
    write("tab_sensitivity", "lcccccccc", [r"& \multicolumn{4}{c}{All economies} & \multicolumn{4}{c}{Fiscal reporters} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}", r"& \multicolumn{2}{c}{Reporting match} & \multicolumn{2}{c}{Difference} & \multicolumn{2}{c}{Reporting match} & \multicolumn{2}{c}{Difference} \\", r"Variant & lag 0 & lag 1 & lag 0 & lag 1 & lag 0 & lag 1 & lag 0 & lag 1 \\"], rows)


def validation():
    t = pd.read_csv(RES / "evidence" / "exposure_validation.csv").set_index("index"); rows = [[n, num(t.matched_pearson[x]), num(t.matched_spearman[x]), num(t.all_events[x]), num(t.economy_year[x]), num(t.mean_tce[x], 3), num(t.mean_own[x], 3)] for x, n in (("P64", LAB["P64"]), ("D", LAB["D"]), ("P34", LAB["P34"]), ("P96", "96-knot exposure"))]
    write("tab_validation", "lcccccc", [r"& \multicolumn{4}{c}{Correlation with TCE-DAT} & \multicolumn{2}{c}{Mean, matched events} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-7}", r"Index & matched & matched, rank & all events & economy-year & TCE-DAT & this paper \\"], rows)


def alignment():
    a = r_("alignment_tests"); rows = []
    for s, sl in (("all", "All economies"), ("without PRI", "Without Puerto Rico")):
        for x in ("P64", "D", "P34"):
            e = r_(f"encompassing_rotation_{x}"); c = [sl if x == "P64" else "", LAB[x]]
            for m in ("calendar", "reporting"):
                z = a[(a["sample"] == s) & (a["index"] == x) & (a.test == f"reallocation terms added to {m} model")].iloc[0]; q = e[(e["sample"] == s) & (e.model == m)].iloc[0]; c += [num(z.stat), f"{z.p:.3f}", f"{q.p_rotation:.2f}"]
            rows.append(c)
        if s == "all": rows.append(r"\addlinespace")
    write("tab_alignment", "llcccccc", [r"& & \multicolumn{3}{c}{Added to the calendar model} & \multicolumn{3}{c}{Added to the reporting model} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}", r"Sample & Index & $F$ & cluster $p$ & rotation $R$ & $F$ & cluster $p$ & rotation $R$ \\"], rows)


def loss():
    rows = []
    for x in ("P64", "D", "P34"):
        z = r_(f"level_loss_{x}"); z = z[z["sample"] == "all"].set_index("term"); d = 1 if x == "D" else 2; T = ["reporting", "calendar", "calendar - reporting", "reporting regressor, both entered", "calendar regressor, both entered"]
        rows += [[LAB[x], *(num(z.b[t], d) for t in T)], ["", *(par(z.se[t], d) for t in T)], ["", *(pv(z.p_rotation[t]) for t in T)]]
    write("tab_loss", "lccccc", [r"& \multicolumn{3}{c}{One at a time} & \multicolumn{2}{c}{Both together} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-6}", r"Index & Reporting & Calendar & Difference & Reporting & Calendar \\"], rows)


def weather_tables():
    """Section 8 and Appendix G. Only model outputs are used in the coefficient columns."""
    ordering = [("storm","Storms"),("flood","Floods"),("drought","Droughts"),("heat","Heatwaves"),("cold","Cold spells")]
    x = r_("weather_display").set_index(["scope","index"])
    rows = []
    for i,(key,label) in enumerate(ordering):
        b, se = [label], [""]
        for scope in ("all","affected"):
            q = x.loc[(scope,key)]
            b.extend(num(q[k],3) for k in ("calendar","reporting","difference"))
            se.extend(par(q[k],3) for k in ("se_calendar","se_reporting","se_difference"))
        if i: rows.append(r"\addlinespace[2pt]")
        rows.extend([b,se])
    write("tab_weather","lcccccc",[
        r"& \multicolumn{3}{c}{All 196 economies} & \multicolumn{3}{c}{16 economies with date changes} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Index & Calendar & Reporting & Difference & Calendar & Reporting & Difference \\"], rows)
    rows=[]
    for key,label in ordering:
        out=[label]
        for scope in ("all","affected","selected"):
            q=x.loc[(scope,key)]
            for lag in range(3):
                out.append(pct(q["w"+str(lag)],1))
        rows.append(out)
    write("tab_weather_lags","lccccccccc",[
        r"& \multicolumn{3}{c}{All 10,161 observations} & \multicolumn{3}{c}{832 observations} & \multicolumn{3}{c}{543 selected rows} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Index & Year 0 & Year 1 & Year 2 & Year 0 & Year 1 & Year 2 & Year 0 & Year 1 & Year 2 \\"],rows)
    rows=[]
    for key,label in ordering:
        out=[label]
        for scope in ("all_obs","selected"):
            q=x.loc[(scope,key)]
            out.extend([num(q.calendar,3),num(q.reporting,3),num(q.difference,3),par(q.se_difference,3)])
        rows.append(out)
    write("tab_weather_check","lcccccccc",[
        r"& \multicolumn{4}{c}{Observed growth only ($n=9{,}913$)} & \multicolumn{4}{c}{Selected observations ($n=543$)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Index & Cal. & Rep. & Diff. & (SE) & Cal. & Rep. & Diff. & (SE) \\"],rows)


if __name__ == "__main__":
    windows(); databases(); incidence(); transfer(); main_table("P64", "tab_main"); main_table("D", "tab_main_D", 1); main_table("P34", "tab_main_P34"); quarterly(); published(); moved(); sensitivity(); validation(); alignment(); loss(); weather_tables()
