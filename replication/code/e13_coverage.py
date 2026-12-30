"""Offline calendar audit for the December 2026 WDI release (run after d02).

The main screen ranks ten quarterly windows as in b02. Where January–December
does not win or the series is absent, count any explicit CY entry in b01.
Edition years are publication dates. A series fit or a printed entry cannot
certify each historical label. Supplemental four-window fits do not affect
the screen. P64 shares use raw exposures. The regression weights in the
sensitivity file are projections for a unit response at lag zero.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b08_concordance import period  # noqa: E402
from panelreg import KS, RES, basis, blocks, fit, load, names, read, sample  # noqa: E402

EVIDENCE = RES / "evidence"


def save(name, frame):
    frame.to_csv(RES / f"coverage_{name}.csv", index=False, float_format="%.10g", lineterminator="\n")


def years(values):
    """Keep the exact labels, including gaps."""
    return " ".join(map(str, sorted(values)))


def official(g, windows):
    """Compare the actual panel vintage with the same published growth as b07."""
    off = read("official_growth.csv")
    pri = read("pri_growth.csv").set_index("fiscal_year")
    np.testing.assert_allclose(g["PRI"].loc[pri.index], pri.wdi_pct, atol=2e-6)
    rows = []
    for iso, group in off.groupby("iso3"):
        w = windows.loc[iso]
        assert group.fye.eq(w.end_mmdd_offset[:5]).all()
        end = group.fy_end_year
        shift = -1 if w.end_mmdd_offset.endswith("+1") else 0
        gaps = {}
        for s in (-1, 0, 1):
            error = g[iso].loc[end + s].to_numpy() - group.growth_pct.to_numpy()
            assert np.isfinite(error).all()
            gaps[s] = np.sqrt(np.mean(error ** 2))
        rows.append(dict(iso3=iso, source="official_growth.csv", first_end_year=end.min(),
                         last_end_year=end.max(), n=len(end), label_minus_end_year=shift,
                         rmse=gaps[shift], rmse_minus1=gaps[-1], rmse_zero=gaps[0], rmse_plus1=gaps[1]))
    summary = pd.DataFrame(rows)
    save("official", summary)

    # Keep the two Puerto Rican publications distinct where they overlap in 2016.
    board = pri.planning_board_pct.dropna()
    extra = pd.DataFrame(dict(iso3="PRI", document="GAO-18-387", page=61,
                              fy_end_year=board.index, growth_pct=board.to_numpy()))
    detail = pd.concat([off[extra.columns], extra], ignore_index=True)
    shifts = summary.set_index("iso3").label_minus_end_year
    detail["label"] = detail.fy_end_year + detail.iso3.map(shifts)
    for col, s in [("wdi_previous_pct", -1), ("wdi_pct", 0), ("wdi_next_pct", 1)]:
        detail[col] = [g[i][t + s] for i, t in zip(detail.iso3, detail.label)]
    detail["gap_pp"] = detail.wdi_pct - detail.growth_pct
    save("growth", detail)
    return detail, pri


def storms(g, detail, pri, windows, q):
    """Recheck the 13 largest moved P64 events against current WDI and dated sources."""
    moved = pd.read_csv(RES / "moved_events_P64.csv")
    a = moved.nlargest(13, "P64")[["sid", "name", "iso3", "date", "cal", "rep", "P64"]].copy()
    a["share_of_moved_P64"] = a.P64 / moved.P64.sum()
    a["period_start"], a["period_end"] = zip(*(period(i, t) for i, t in zip(a.iso3, a.rep)))
    dates = pd.to_datetime(a.date).dt.date
    assert dates.between(a.period_start, a.period_end).all()
    a["days_after_close"] = [(day - period(i, t)[1]).days for day, i, t in zip(dates, a.iso3, a.cal)]
    assert a.days_after_close.gt(0).all() and (a.cal == a.rep - 1).all()
    for col, s in [("wdi_calendar_label_pct", -1), ("wdi_reporting_label_pct", 0), ("wdi_next_label_pct", 1)]:
        a[col] = [g[i][t + s] for i, t in zip(a.iso3, a.rep)]
    a = a.merge(detail[["iso3", "label", "document", "growth_pct", "gap_pp"]],
                left_on=["iso3", "rep"], right_on=["iso3", "label"], how="left").drop(columns="label")
    for col in ("planning_board_nominal_musd", "wdi_nominal_musd", "wdi_2013_07_pct"):
        a[col] = a.rep.map(pri[col]).where(a.iso3 == "PRI")
    a["rule_evidence_class"] = a.iso3.map(windows.evidence_class)
    a["quarterly_test_at_label"] = a.rep.between(a.iso3.map(q.y0), a.iso3.map(q.y1))
    a["same_label_benchmark"] = np.select(
        [a.growth_pct.notna(), a.planning_board_nominal_musd.notna(), a.quarterly_test_at_label],
        ["real growth", "nominal level only", "quarterly comparison"], default="none in these files")
    assert len(a) == 13
    save("events", a)


def documents(calendar):
    """Link rows left uncoded by b01, using the printed names and recognizable OCR variants."""
    docs = pd.read_csv(EVIDENCE / "calendar_documents.csv")
    aliases = {"KOR": "Korea, Rep", "VNM": "Vietnam", "SOM": "Somalia", "VEN": "Venezuela"}
    fragments = {aliases.get(i, name): i for i, name in calendar.name.items()}
    fragments.update({"Ma-uritius": "MUS", "Mozamnbique": "MOZ", "El Saivador": "SLV",
                      "Korea. Pep. Korean won": "KOR", "United.States": "USA", "Philippi'nes": "PHL"})
    for fragment, iso in fragments.items():
        hit = docs.iso3.isna() & docs.printed.str.contains(fragment, regex=False, na=False)
        docs.loc[hit, "iso3"] = iso
    docs = docs[docs.iso3.isin(calendar.index)]
    assert not docs.duplicated(["iso3", "year"]).any()
    for basis in ("CY", "FY"):
        entries = docs[(docs.year < 2026) & (docs.basis == basis)]
        calendar["editions_" + basis] = entries.groupby("iso3").year.agg(years)
    calendar["explicit_basis_2026"] = docs[docs.year == 2026].set_index("iso3").basis


def calendar_audit(d, q, obs):
    c = read("economies.csv").set_index("iso3")
    c = c[c.index.isin(d.iso3)]
    cal = c.loc[~c.fiscal_reporter, ["name"]].copy()  # Samoa remains a fiscal reporter
    assert q.index.is_unique and (q.n == q.y1 - q.y0 + 1).all()
    tests = q[["sa", "n", "y0", "y1", "best", "rmse_best", "rmse_cal", "second", "rmse_second"]].copy()
    tests["panel"] = np.select([q.index.isin(cal.index), q.index.isin(c.index)],
                               ["calendar", "fiscal"], default="outside")
    for i in tests.index[tests.panel == "fiscal"]:
        t = tests.at[i, "y0"]
        end = period(i, t)[1]
        assert tests.at[i, "best"] == 4 * (end.year - t) + end.month // 3 - 4
    tests["result"] = np.select([q.best == 0, tests.panel == "fiscal"],
                                ["calendar best", "fiscal best"], default="other window best")
    save("quarterly", tests.reset_index())
    print(pd.crosstab(tests.panel, tests.result).to_string())
    documents(cal)
    cal = cal.join(tests[["n", "y0", "y1", "best", "rmse_best", "rmse_cal"]])
    # A calendar minimum is a ranking, even where the fit is poor.
    printed = cal.editions_CY.notna() | cal.explicit_basis_2026.eq("CY")
    cal["support"] = np.select([cal.best == 0, printed], ["calendar best", "documentation only"],
                               default="default")
    p = d[d.iso3.isin(cal.index)][["iso3", "t", "g"]].copy()
    p = p.join(cal[["y0", "y1", "best"]], on="iso3")
    p["overlap"] = (p.best == 0) & p.t.between(p.y0, p.y1)
    available = read("quarterly_years.csv").dropna()
    # Check actual presence of each label, beyond the contiguous test-year count.
    overlap = p[p.overlap].merge(available, on=["iso3", "t"], validate="1:1")
    assert len(overlap) == p.overlap.sum()
    e = read("events_labeled.csv")
    assert e.loc[e.iso3.isin(cal.index), "cal"].eq(e.loc[e.iso3.isin(cal.index), "rep"]).all()
    p = p.join(e.groupby(["iso3", "cal"]).P64.sum(), on=["iso3", "t"]).fillna({"P64": 0})
    cal["country_years"] = p.groupby("iso3").size()
    cal["P64"] = p.groupby("iso3").P64.sum()
    cal["overlap_rows"] = p.groupby("iso3").overlap.sum()
    cal["overlap_P64"] = p.P64.where(p.overlap, 0).groupby(p.iso3).sum()
    cal["overlap_years"] = p[p.overlap].groupby("iso3").t.agg(years)
    # Some economies miss the ten-window comparison but have shorter four-window runs.
    short = available[available.iso3.isin(cal.index.difference(q.index))]
    short = short.merge(obs[["iso3", "t", "g"]].dropna(), on=["iso3", "t"])
    cal["other_four_window_years"] = short.groupby("iso3").t.agg(years)
    for k in ["calendar", "june", "september", "march"]:
        cal["other_rmse_" + k] = np.sqrt((short[k] - short.g).pow(2).groupby(short.iso3).mean())
    save("calendar", cal.reset_index())

    out = cal.groupby("support").agg(economies=("name", "size"), country_years=("country_years", "sum"),
                                     P64=("P64", "sum"))
    out.loc["all calendar reporters"] = out.sum()
    out.loc["of calendar best, in test years"] = [overlap.iso3.nunique(), p.overlap.sum(), cal.overlap_P64.sum()]
    out["share_calendar_P64"] = out.P64 / cal.P64.sum()
    # d02 counts each exposure once if either eligible label enters the sample.
    keys = pd.MultiIndex.from_frame(d[["iso3", "t"]])
    calendar_in = pd.MultiIndex.from_frame(e[["iso3", "cal"]]).isin(keys)
    reporting_in = pd.MultiIndex.from_frame(e[["iso3", "rep"]]).isin(keys)
    scope = calendar_in | (reporting_in & e.supported)
    out["share_all_P64"] = out.P64 / e.loc[scope, "P64"].sum()
    print(out.round(5).to_string())
    save("summary", out.reset_index())
    return cal, pd.MultiIndex.from_frame(overlap[["iso3", "t"]])


def sensitivity(A, d, cal, overlap):
    """Re-estimate the pooled model and the common regression with split slopes."""
    fiscal = ~d.iso3.isin(cal.index)
    masks = {
        "all": d.iso3.notna(),
        "drop default": fiscal | d.iso3.isin(cal.index[cal.support != "default"]),
        "calendar best and fiscal": fiscal | d.iso3.isin(cal.index[cal.best == 0]),
        "calendar overlap and fiscal": fiscal | pd.MultiIndex.from_frame(d[["iso3", "t"]]).isin(overlap),
        "omit MMR": d.iso3 != "MMR",
        "omit TON": d.iso3 != "TON",
    }
    rows = []
    for test, mask in masks.items():
        z = d[mask]
        C, R, *_ = blocks(A, z, "P64")
        Q, f = basis(z), z.fy.to_numpy()[:, None]
        for model in ["pooled", "fiscal split"]:
            design = [C, R] if model == "pooled" else [np.hstack([X * f, X * ~f]) for X in (C, R)]
            c, r = [fit(z.g.to_numpy(), X, Q, z.iso3.to_numpy()) for X in design]
            G = np.linalg.lstsq(c["X"], r["X"], rcond=1e-10)[0]
            se = np.linalg.norm(c["psi"] - r["psi"], axis=0)
            for j, k in enumerate(KS):
                rows.append(dict(sample=test, model=model, economies=c["G"], n=c["n"], lag=k,
                                 weight=G[j, KS.index(0)], calendar=c["b"][j], reporting=r["b"][j],
                                 difference=c["b"][j] - r["b"][j], se_difference=se[j],
                                 se_calendar=np.sqrt(c["V"][j, j]), se_reporting=np.sqrt(r["V"][j, j])))
    save("sensitivity", pd.DataFrame(rows))


def weather(windows):
    """Window eligibility in the 16 economies, irrespective of numerical changes to any index."""
    red = read("published_redated.csv")
    panel = read("published_panel.csv")
    panel = panel[panel.iso3.isin(red.iso3)]
    index = ["storm", "flood", "drought", "heat", "cold"]
    assert red[index].isna().sum(axis=1).isin([0, 5]).all()
    lag_terms = [prefix + term for prefix in ("L.", "L2.") for term in index]
    assert red[lag_terms].notna().all().all()
    red["lag_only"] = red[index].isna().all(axis=1)
    joined = panel[["iso3", "year"]].merge(red[["iso3", "year", "lag_only"]], how="outer",
                                           indicator=True, validate="1:1")
    assert not joined._merge.eq("right_only").any()
    labels = names() | {"EGY": "Egypt", "NPL": "Nepal", "UGA": "Uganda"}
    rows = []
    for i, z in joined.groupby("iso3"):
        w = windows.loc[i]
        selected = z._merge.eq("both")
        current = z.lag_only.eq(False)
        lag = z.lag_only.eq(True)
        assert selected.equals(current | lag)
        assert z.year[selected].between(w.label_first + 1, w.label_last).all()
        rows.append(dict(iso3=i, name=labels[i], start_mmdd_offset=w.start_mmdd_offset,
                         end_mmdd_offset=w.end_mmdd_offset, evidence_class=w.evidence_class,
                         first_year=z.year.min(), last_year=z.year.max(), n=len(z),
                         selected=selected.sum(), current_and_lags=current.sum(), lags_only=lag.sum(),
                         unchanged=(~selected).sum(), current_and_lags_years=years(z.year[current]),
                         lags_only_years=years(z.year[lag]), unchanged_years=years(z.year[~selected])))
    out = pd.DataFrame(rows)
    assert (len(out), out.n.sum(), out.selected.sum(), out.lags_only.sum()) == (16, 832, 543, 3)
    save("weather", out)


def main():
    A, obs = load()
    d = sample(obs)
    windows = read("windows.csv")
    windows = windows[(windows.source == "WDI 2026-12") & windows.evidence_class.isin(["O", "P", "Q"])].set_index("iso3")
    q = pd.read_csv(EVIDENCE / "quarterly_test.csv").set_index("iso3")
    g = 100 * np.expm1(obs.set_index(["iso3", "t"]).g / 100)
    detail, pri = official(g, windows)
    storms(g, detail, pri, windows, q)
    cal, overlap = calendar_audit(d, q, obs)
    sensitivity(A, d, cal, overlap)
    weather(windows)


if __name__ == "__main__":
    main()
