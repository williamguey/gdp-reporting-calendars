"""Regenerate journal figures from the compact replication data and results."""
from pathlib import Path
import sys
code=Path(__file__).resolve().parent
sys.path[:0]=[str(code/"charts"), str(code)]
from journal import *
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from b08_concordance import CAL, W, window
from panelreg import names
import weather, maria, australia, examples, moved, transfer, estimates, days, regroup, offset
K=list(range(-2,4))
KL=[str(k).replace("-", "−") for k in K]
LIGHT="0.86"


def windows():
    """Months covered by the label L in the economies with documented fiscal windows, and by database."""
    R = {(r[0], r[1]): r for r in W if r[4]}; M = "WDI 2026-12"; r = lambda i, s=M: R[(i, s)]
    rows = [("World Development Indicators", None), ("Calendar-year economies", CAL), ("India, Myanmar, New Zealand", r("IND")), ("Iran", r("IRN")), ("Haiti, Marshall Is., Micronesia, Palau", r("HTI")),
            ("Nepal, Ethiopia (July)", r("NPL")), ("Australia, Bangladesh, Pakistan,\nPuerto Rico, Tonga, Samoa (from 2004)", r("AUS")),
            ("Australia, by database", None), ("WDI", r("AUS")), ("IMF World Economic Outlook", r("AUS", "IMF WEO 2026-12")), ("UN, Penn World Table", r("AUS", "UN AMA 2026-12")),
            ("New Zealand, by database", None), ("WDI, UN, Penn World Table", r("NZL")), ("IMF World Economic Outlook", CAL),
            ("Samoa (labels 2016\u20132023), by database", None), ("WDI, IMF World Economic Outlook", r("WSM")), ("UN", CAL)]
    for a, b in ((("AUS", "UN AMA 2026-12"), ("AUS", "PWT 11.0")), (("NZL", M), ("NZL", "UN AMA 2026-12")), (("NZL", M), ("NZL", "PWT 11.0")), (("WSM", M), ("WSM", "IMF WEO 2026-12")), (("IND", M), ("MMR", M)), (("IND", M), ("NZL", M)), (("AUS", M), ("PRI", M)), (("AUS", M), ("TON", M)), (("AUS", M), ("BGD", M)), (("AUS", M), ("PAK", M)), (("HTI", M), ("FSM", M)), (("HTI", M), ("PLW", M)), (("HTI", M), ("MHL", M))):
        assert R[a][4:6] == R[b][4:6], (a, b)                                    # rows drawn together share one window
    f, ax = plt.subplots(figsize=(6.3, 4.6)); y = 0; ticks, labs = [], []; L = 2001        # any non-leap label year
    for n, w in rows:
        if w is None:
            y -= .3; ax.text(-.02, y, n, transform=ax.get_yaxis_transform(), ha="right", va="center", style="italic"); y -= 1; continue
        y -= .3 if "\n" in n else 0; a, b = window(w, L); ax.barh(y, (b - a).days + 1, left=mdates.date2num(a), height=.62, color=LIGHT if w is CAL or w[4] == (1, 1, 0) else "0.54", edgecolor="black", linewidth=.5)
        ticks.append(y); labs.append(n); y -= 1.3 if "\n" in n else 1
    ax.set_yticks(ticks, labs, linespacing=.95); ax.tick_params(axis="y", length=0); ax.set_xlim(mdates.date2num(pd.Timestamp(L - 1, 6, 15)), mdates.date2num(pd.Timestamp(L + 1, 7, 15))); ax.set_ylim(y + .3, .3)
    for q in (L, L + 1): ax.axvline(mdates.date2num(pd.Timestamp(q, 1, 1)), color="black", lw=.6, ls="--")
    ax.axvline(mdates.date2num(pd.Timestamp(L, 9, 20)), color="black", lw=1, ls=":")
    t = [pd.Timestamp(q, m, 1) for q, m in ((L - 1, 7), (L - 1, 10), (L, 1), (L, 4), (L, 7), (L, 10), (L + 1, 1), (L + 1, 4), (L + 1, 7))]
    ax.set_xticks([mdates.date2num(q) for q in t], ["Jul\nL − 1", "Oct", "Jan\nL", "Apr", "Jul", "Oct", "Jan\nL + 1", "Apr", "Jul"]); save(f, "fig_windows")


def distributions():
    c = read_res("incidence_by_economy").set_index("iso3"); nm = names(); c = c[c.sum_P64 > 5e-4].sort_values("sum_P64"); f, ax = plt.subplots(1, 2, figsize=(6.3, 2.75), gridspec_kw={"width_ratios": [1.15, 1], "wspace": .3})
    y = np.arange(len(c)); keep = c.sum_P64 - c.moved_P64; ax[0].barh(y, keep, color=LIGHT, edgecolor="black", linewidth=.5, label="label year unchanged"); ax[0].barh(y, c.moved_P64, left=keep, color=DARK, edgecolor="black", linewidth=.5, label="label year changes")
    ax[0].set_yticks(y, [nm[i] for i in c.index]); ax[0].set_xlabel("Summed exposure to 64-knot winds, 1980–2019"); ax[0].set_title("(a) Fiscal reporters"); ax[0].legend(loc="lower right"); ax[0].tick_params(axis="y", length=0)
    m = read_res("exposure_by_month"); m = m[m["index"] == "P64"]; x = np.arange(1, 13)
    for g, s, col in (("calendar-year economies", -.2, LIGHT), ("fiscal reporters", .2, DARK)):
        z = m[m.group == g].set_index("month").exposure.reindex(x).fillna(0); ax[1].bar(x + s, 100 * z / z.sum(), .4, color=col, edgecolor="black", linewidth=.5, label=g)
    ax[1].set_xticks(x, list("JFMAMJJASOND")); ax[1].set_ylabel("Percent of exposure"); ax[1].set_title("(b) Month of exposure"); ax[1].set_ylim(0, 54); ax[1].legend(loc="upper left", borderaxespad=0); save(f, "fig_distributions")


def read_res(n):
    return pd.read_csv(RES / f"{n}.csv", keep_default_na=False, na_values=[""])


def quarterly():
    q = read_res("quarterly_constructed_years"); q = q[(q["index"] == "P64") & (q.reporting_year == "june")].set_index("k"); p = read_res("quarterly_path"); p = p[p["index"] == "P64"]; f, ax = plt.subplots(1, 2, figsize=(6.75, 2.65), gridspec_kw={"wspace": .22}); x = np.arange(6)
    ax[0].errorbar(x - .12, q.true_window, 1.96 * q.se_true, fmt="o", color="black", ms=4.5, mfc="black", mec="black", ecolor="black", elinewidth=.7, capsize=2, label="reporting-period match"); ax[0].errorbar(x + .12, q.calendar_match, 1.96 * q.se_calendar, fmt="D", color="black", ms=4.1, mfc="white", mec="black", ecolor="black", elinewidth=.7, capsize=2, label="calendar-year match")
    ax[0].plot(x + .3, q.predicted_calendar, "x", color="black", ms=4.5, mew=.9, label="implied calendar estimate"); ax[0].axhline(0, color="black", lw=.6); ax[0].set_xticks(x, KL); ax[0].set_xlabel("Lag in years"); ax[0].set_ylabel("Log points"); ax[0].set_title("(a) Annual growth, constructed June years")
    ax[1].axhline(0, color="black", lw=.6); ax[1].axvline(-.5, color="black", lw=.6, ls=":"); ax[1].fill_between(p.quarter, p.level - 1.96 * p.se, p.level + 1.96 * p.se, color="0.88", lw=0, label="95% interval"); ax[1].plot(p.quarter, p.level, "-o", color="black", ms=3, lw=.9, label="GDP level")
    ax[1].set_xticks(range(-4, 9, 2)); ax[1].set_xlabel("Quarters since the storm"); ax[1].set_ylabel("Log points"); ax[1].set_title("(b) Quarterly GDP relative to quarter −1"); ax[1].legend(loc="lower left", ncol=2, fontsize=8.5)
    h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(.5, -.08)); save(f, "fig_quarterly")


if __name__ == "__main__":
    for plot in (maria.build, australia.build, moved.build, transfer.main, estimates.main, weather.main,
                 windows, examples.build, distributions, days.build, offset.main, quarterly, regroup.main):
        with mpl.rc_context():
            plot()
