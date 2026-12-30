"""Figure A4. The 34 pairs that change label: days after the close of the calendar-matched GDP year against exposure.

Pairs: sample scope of code/d02_incidence.py, P64 > 0, label changed (data/events_labeled.csv), checked against
results/moved_events_P64.csv and results/sample_facts.json. No trend is drawn. Pairs under 1 percent are stacked
below the axis so that every observation stays visible."""
import json

import numpy as np
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path as MPath

import gcdata as D
from gcstyle import GREY, INK, ML, MUTED, MID, T_BODY, T_NOTE, T_SMALL, WHITE, W, Page, nice_name

SMALL = 0.01          # pairs under 1 percent of population go to the stacked band
R = 0.040             # half diagonal of an open mark, inches (the outline adds to it)
RF = 0.050            # half diagonal of a filled mark, which loses a white edge
GAP = 0.012
SEP = 0.078           # filled marks closer than this in both directions are drawn side by side at this distance
# layout of the direct labels, keyed by (economy, storm, calendar year): mode, alignment, offset right, offset down (inches)
#   mode 1: "Name year, Economy" on one line   mode 2: economy on a second line   mode n: name and year only (Puerto Rico group)
LAB = {
    ("HTI", "MATTHEW", 2016): ("1", "left", -0.045, -0.105), ("HTI", "TOMAS", 2010): ("1", "right", -0.085, 0.03),
    ("PLW", "HAIYAN", 2013): ("1", "right", -0.03, -0.105), ("PRI", "IRENE", 2011): ("1", "left", -0.10, -0.135),
    ("PLW", "BOPHA", 2012): ("1", "left", 0.085, 0.03),
    ("PRI", "IRMA", 2017): ("n", "right", -0.085, 0.03), ("PRI", "HUGO", 1989): ("n", "left", 0.085, 0.03),
    ("PRI", "HORTENSE", 1996): ("n", "right", -0.085, 0.03), ("PRI", "MARILYN", 1995): ("n", "left", 0.085, 0.03),
    ("PRI", "MARIA", 2017): ("n", "right", -0.085, 0.03), ("PRI", "GEORGES", 1998): ("n", "left", 0.085, 0.03),
    ("BGD", "SIDR", 2007): ("2", "right", -0.085, -0.035), ("BGD", "UNNAMED", 1988): ("2", "left", -0.10, 0.165),
    ("WSM", "EVAN", 2012): ("2", "left", 0.085, -0.035), ("TON", "CORA", 1998): ("2", "right", -0.085, -0.035),
    ("TON", "WAKA", 2001): ("2", "right", 0.05, -0.235),
}


def data():
    m = D.scope(); v = m[m.moved & (m.P64 > 0)].copy()
    v["days"] = [D.days_after_close(i, d, c) for i, d, c in zip(v.iso3, v.day, v.cal)]
    v = v.sort_values(["days", "P64"], ascending=[True, False]).reset_index(drop=True)
    ref = D.read(D.RES / "moved_events_P64.csv"); facts = json.load(open(D.RES / "sample_facts.json"))
    got = {(r.sid, r.iso3): (r.days, r.P64) for r in v.itertuples()}; want = {(r.sid, r.iso3): (r.days_after_close, r.P64) for r in ref.itertuples()}
    assert got.keys() == want.keys() and all(got[k][0] == want[k][0] and abs(got[k][1] - want[k][1]) < 1e-9 for k in got)
    s = sorted(int(x) for x in v.days); med = float(np.median(s))
    assert len(s) == 34 and v.sid.nunique() == 33 and v.iso3.nunique() == 8 and (v.days > 0).all()
    assert (s[16], s[17]) == (144, 148) and med == 146.0 and med not in s and facts["days_after_close"] == [s[0], med, s[-1]] == [4, 146.0, 183]
    same = {int(k): [(r.name, r.iso3) for r in z.itertuples()] for k, z in v.groupby("days") if len(z) > 1}
    assert same == {36: [("TOMAS", "HTI"), ("HAIYAN", "FSM")], 161: [("SAM", "AUS"), ("THELMA", "AUS")], 183: [("WAKA", "TON"), ("CHRISTINE", "AUS")]}, same
    twice = v[v.sid.duplicated(keep=False)]; assert sorted(zip(twice.name, twice.iso3)) == [("HAIYAN", "FSM"), ("HAIYAN", "PLW")]
    return dict(v=v, s=s, median=med, same=same, small=v[v.P64 < SMALL], big=v[v.P64 >= SMALL])


def diamond(a, x, y, filled=True, z=5):
    r = RF if filled else R
    a.add_patch(Polygon([(x - r, y), (x, y - r), (x + r, y), (x, y + r)], closed=True, fc=MID if filled else WHITE, ec=WHITE if filled else MID,
                        lw=0.7 if filled else 1.0, zorder=z, joinstyle="miter"))


def build():
    d = data(); v = d["v"]; nm = D.econ_names(); H = 5.76; P = Page(H)
    a = P.frame(0, 0, W, H)
    x0, x1 = 0.84, 6.90; y100, y0 = 1.34, 3.89; sx = (x1 - x0) / 190; sy = (y0 - y100) / 100
    px = lambda day: x0 + day * sx; py = lambda share: y0 - 100 * share * sy
    # ---------------------------------------------------------------- scales
    for p in (25, 50, 75, 100):
        a.plot([x0, x1], [y0 - p * sy] * 2, color=GREY, lw=0.5, zorder=1)
        a.text(x0 - 0.10, y0 - p * sy, f"{p}%", fontsize=T_NOTE, color=MUTED, ha="right", va="center_baseline")
    a.plot([x0, x1], [y0, y0], color=MUTED, lw=0.7, zorder=3.5); a.text(x0 - 0.10, y0, "0", fontsize=T_NOTE, color=MUTED, ha="right", va="center_baseline")
    a.text(ML, y100 - 0.215, "Share of population in 64-knot winds", fontsize=T_NOTE, color=MUTED, ha="left", va="baseline")
    ya = y0 + 0.60
    a.plot([x0, x1], [ya, ya], color=INK, lw=0.8, zorder=1)
    for t in range(0, 181, 30):
        a.plot([px(t)] * 2, [ya, ya + 0.045], color=INK, lw=0.8, zorder=1)
        a.text(px(t), ya + 0.175, f"{t}", fontsize=T_SMALL, color=INK, ha="center", va="baseline")
    a.text(x0, ya + 0.36, "Days from the close of the calendar-matched GDP year to the storm's peak day", fontsize=T_SMALL, color=INK, ha="left", va="baseline")
    # ---------------------------------------------------------------- median
    xm = px(d["median"])
    a.plot([xm, xm], [y100 - 0.16, ya], color=INK, lw=0.7, zorder=1.5, dashes=(2.2, 1.8))
    a.text(xm, y100 - 0.215, f"median {d['median']:.0f} days", fontsize=T_SMALL, color=INK, ha="center", va="baseline")
    # ---------------------------------------------------------------- pairs of 1 percent or more, at their value
    big = d["big"]; pos = {}
    assert {(r.iso3, r.name, int(r.cal)) for r in big.itertuples()} == set(LAB), "label table and data differ"
    for r in big.itertuples():
        pos[(r.iso3, r.name)] = (px(r.days), py(r.P64))
    keys = list(pos); close = [(p, q) for i, p in enumerate(keys) for q in keys[i + 1:] if abs(pos[p][0] - pos[q][0]) < SEP and abs(pos[p][1] - pos[q][1]) < SEP]
    assert close == [(("PRI", "MARIA"), ("PRI", "GEORGES"))], close           # the only two filled marks that would hide each other, drawn side by side
    (p, q), mid = close[0], (pos[close[0][0]][0] + pos[close[0][1]][0]) / 2
    pos[p] = (mid - SEP / 2, pos[p][1]); pos[q] = (mid + SEP / 2, pos[q][1])
    box = dict(fc=WHITE, ec="none", pad=1.2)                                   # labels interrupt the grid lines they sit on
    for r in big.itertuples():
        x, y = pos[(r.iso3, r.name)]; diamond(a, x, y)
        mode, ha, dx, dy = LAB[(r.iso3, r.name, int(r.cal))]; first = f"{nice_name(r.name)} {r.cal}"
        if mode == "2":
            a.text(x + dx, y + dy, first, fontsize=T_SMALL, color=INK, ha=ha, va="baseline", zorder=3, bbox=box)
            a.text(x + dx, y + dy + 0.13, nm[r.iso3], fontsize=T_NOTE, color=MUTED, ha=ha, va="baseline", zorder=3, bbox=box)
        else:
            a.text(x + dx, y + dy, first if mode == "n" else f"{first}, {nm[r.iso3]}", fontsize=T_SMALL, color=INK, ha=ha, va="baseline", zorder=3, bbox=box)
    xi, yi = pos[("PRI", "IRENE")]; a.plot([xi, xi], [yi - RF - 0.008, yi - 0.112], color=MUTED, lw=0.6, zorder=4)
    # Puerto Rico's six September storms under one bracket
    pr = big[(big.iso3 == "PRI") & (big.days >= 60)]; assert len(pr) == 6 and (big[(big.days >= pr.days.min()) & (big.days <= pr.days.max())].iso3 == "PRI").all()
    xa, xb = px(pr.days.min()) - RF - 0.01, px(pr.days.max()) + RF + 0.01; yb = y100 - 0.16
    a.plot([xa, xa, xb, xb], [yb + 0.04, yb, yb, yb + 0.04], color=MUTED, lw=0.7, zorder=2)
    a.text((xa + xb) / 2, y100 - 0.215, nm["PRI"], fontsize=T_SMALL, color=INK, fontweight="bold", ha="center", va="baseline")
    # ---------------------------------------------------------------- pairs under 1 percent, stacked on a line, no vertical scale
    small = d["small"].sort_values(["days", "iso3"]); D2 = 2 * R + GAP; rows = []; yrow = y0 + 0.31; spot = {}
    for r in small.itertuples():
        x = px(r.days); k = 0
        while any(abs(x - q) < D2 - 1e-9 for q in (rows[k] if k < len(rows) else [])):
            k += 1
        if k == len(rows):
            rows.append([])
        rows[k].append(x); spot[(r.iso3, r.name, int(r.cal))] = (x, yrow - k * D2); diamond(a, x, yrow - k * D2, filled=False)
    assert len(spot) == len(small) == 18 and len(rows) <= 3 and yrow - (len(rows) - 1) * D2 - R > y0 + 0.04
    groups = [(i, z) for i, z in small.groupby("iso3", sort=False)]
    spans = {i: (z.days.min(), z.days.max()) for i, z in groups}
    for i, (lo, hi) in spans.items():                                    # each economy's marks lie side by side, no other economy between them
        assert all(not (lo <= r.days <= hi) for r in small.itertuples() if r.iso3 != i), i
        xa, xb = px(lo) - R - 0.01, px(hi) + R + 0.01; yb = yrow + R + 0.045
        a.plot([xa, xa, xb, xb], [yb - 0.035, yb, yb, yb - 0.035], color=MUTED, lw=0.7, zorder=2)
        a.text((xa + xb) / 2, yb + 0.135, nm[i], fontsize=T_NOTE, color=MUTED, ha="center", va="baseline")
    a.text(x0, yrow + 0.03, f"{len(small)} pairs under 1%", fontsize=T_NOTE, color=MUTED, ha="left", va="baseline")
    # ---------------------------------------------------------------- Haiyan, one storm in two economies
    (hx, hy), (fx, fy) = pos[("PLW", "HAIYAN")], spot[("FSM", "HAIYAN", 2013)]
    path = MPath([(hx + RF * 0.8, hy + RF * 0.8), (hx + 0.24, (hy + fy) / 2), (fx + R * 0.85, fy - R * 0.85)], [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3])
    a.add_patch(PathPatch(path, fc="none", ec=INK, lw=0.8, zorder=4, capstyle="round"))
    # ---------------------------------------------------------------- note
    sm = d["same"]; assert sorted(sm) == [36, 161, 183]
    mg = v[v.name.isin(["MARIA", "GEORGES"]) & (v.iso3 == "PRI")]; assert sorted(mg.days) == [82, 83] and (mg.P64 == 1).all()
    P.save("fig_days")
    return d


if __name__ == "__main__":
    build()
