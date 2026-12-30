"""Figure A6. The same quarters cut into four kinds of year, and what each match then estimates."""
from common import *  # noqa: F403

R = table("quarterly_constructed_years.csv", REF / "results"); R = R[R["index"] == "P64"].set_index(["reporting_year", "k"])
# rows run from no displacement to the largest; shift in quarters from December, as in code/e05_quarterly.py
ROWS = [("calendar", 0, "December"), ("march", 1, "March"), ("september", -1, "September"), ("june", -2, "June")]
FIRST = 4 * 2016 + 2                                    # first quarter drawn, July to September 2016
SEASON = (4 * 2017 + 2, 4 * 2017 + 3)                   # July to December 2017
LT, Q = 1.42, .32                                       # left edge of the timeline and width of a quarter
U, X = .1655, (-3.6, 4.75); LA = 4.25; LB = LA + U * (X[1] - X[0]) + .07
TOP, PITCH, FOOT = 1.68, .80, .07                       # top of the rows, row pitch and room for the p values under the June row
ROT = table("quarterly_randomization.csv").set_index("statistic")
P_JUNE = {k: ROT.loc[f"difference, lag {k}","p_basin"] for k in [0,1]}


def labels(shift):
    """GDP label of each quarter drawn: year L holds quarters 4L + shift to 4L + shift + 3."""
    return [(FIRST + i - shift) // 4 for i in range(8)]


def timeline(p, top, shift):
    a = p.axes(LT, top, 8 * Q, PITCH, xlim=(0, 8), ylim=(PITCH, 0)); a.axis("off"); a.patch.set_alpha(0); lab = labels(shift); y, h = .35, .25
    for i in (2, 6):                                     # calendar 2017
        a.plot([i, i], [0, PITCH], color=MUTED, lw=.8, ls=(0, (2, 2)), zorder=1)
    for L in sorted(set(lab)):
        c = [i for i, v in enumerate(lab) if v == L]; own = L == 2017; x0, x1 = c[0], c[-1] + 1; line = dict(color=DARK if own else MUTED, lw=1.2 if own else .7, zorder=6 if own else 5, clip_on=False, solid_capstyle="projecting")
        a.add_patch(Rectangle((x0, y), x1 - x0, h, fc=PALE if own else "white", lw=0, zorder=2))
        for i in c:                                      # coloured blocks for July to December 2017
            if FIRST + i in SEASON:
                a.add_patch(Rectangle((i, y), 1, h, zorder=3, lw=0, **(dict(fc=DARK) if own else dict(fc=SHADE, ec=MID, hatch="////"))))
        for i in c[1:]:
            inside = FIRST + i in SEASON and FIRST + i - 1 in SEASON
            a.plot([i, i], [y, y + h], color=("white" if own else MID) if inside else GREY, lw=.8, zorder=4)
        a.plot([x0, x1], [y, y], **line); a.plot([x0, x1], [y + h, y + h], **line)
        for x, closed in ((x0, x0 > 0 or len(c) == 4), (x1, x1 < 8 or len(c) == 4)):      # a year that runs off the page stays open
            if closed:
                a.plot([x, x], [y, y + h], **line)
        moved = [i for i in c if FIRST + i in SEASON and not own]
        if moved:
            a.add_patch(Rectangle((moved[0], y), len(moved), h, fill=False, ec=MID, lw=1.2, zorder=8, joinstyle="miter"))
        a.text((x0 + x1) / 2, y - .065, f"GDP {L}" if len(c) > 1 else str(L), ha="center", va="bottom", fontsize=NOTE, color=DARK if own else MUTED, weight="bold" if own else "normal", zorder=7, bbox=dict(fc="white", ec="none", pad=1.8))


def main():
    p = Page(5.82 + FOOT)
    p.text(LT, .90, "GDP year of a storm in 2017", size=HEAD, weight="bold"); p.text(LT, 1.06, "Shading marks July to December", color=MUTED)
    p.text(LA, .90, "Estimated growth response", size=HEAD, weight="bold"); p.text(LA, 1.06, "Log points at full exposure", color=MUTED)
    x = LT
    for kind, t in (("reporting", "stays in 2017"), ("calendar", "falls in 2018")):
        s = dict(fc=DARK, ec=DARK) if kind == "reporting" else dict(fc=SHADE, ec=MID, hatch="//////")
        p.block(x, 1.155, .15, .105, zorder=3, **{**s, "lw": 1}); p.text(x + .21, 1.25, t); x += .21 + text_width(t) + .17
    x = LA
    for kind, t in (("reporting", "Reporting"), ("calendar", "Calendar"), ("difference", "Difference")):
        p.mark(x + .1, 1.215, kind); p.text(x + .245, 1.25, t); x += .245 + text_width(t) + .13
    p.text(M, 1.58, "Year ends in", color=MUTED)
    for i, t in ((1, "2016"), (4, "Calendar 2017"), (7, "2018")):
        p.text(LT + i * Q, 1.58, t, ha="center", color=MUTED)
    ax = {}
    for k, left, t in ((0, LA, "Storm\u2019s year"), (1, LB, "1 year after")):
        p.text(left - U * X[0], 1.58, t, weight="bold", ha="center")
        a = ax[k] = p.axes(left, TOP, U * (X[1] - X[0]), 4 * PITCH + FOOT, xlim=X, ylim=(4 * PITCH + FOOT, 0)); a.patch.set_alpha(0); a.set_yticks([]); a.spines["left"].set_visible(False); a.tick_params(length=0, pad=4)
        a.set_xticks(range(-2, 5, 2), ["\u22122", "0", "2", "4"]); a.set_axisbelow(True); a.grid(axis="x", color=GREY, lw=.5); a.axvline(0, color=MUTED, lw=.9, zorder=1)
    for r, (key, shift, name) in enumerate(ROWS):
        y = PITCH * r; late = R.loc[(key, 1), "own_year_recorded_here"]; p.rule(M, W - M, TOP + y)
        p.text(M, TOP + y + .43, name, size=HEAD, weight="bold"); p.text(M, TOP + y + .59, "Calendar year" if key == "calendar" else f"{abs(100 * late):.0f}% a year late", color=MUTED)
        timeline(p, TOP + y, shift)
        for k, a in ax.items():
            v = R.loc[(key, k)]
            for s, b, se, kind in ((.21, v.true_window, v.se_true, "reporting"), (.40, v.calendar_match, v.se_calendar, "calendar"), (.59, v.difference, v.se_difference, "difference")):
                interval(a, y + s, b, b - 1.96 * se, b + 1.96 * se, kind)
            if key == "calendar":
                a.text(.55, y + .59, "Identical", fontsize=NOTE, color=MUTED, va="center")
            if key == "june":
                a.text(v.difference, y + .74, f"R = {P_JUNE[k]:.2f}", fontsize=NOTE, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=.6))
    p.save("fig_regroup")


if __name__ == "__main__":
    main()
