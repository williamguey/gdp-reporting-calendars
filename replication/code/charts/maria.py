"""Figure 1. Hurricane Maria: one storm day, two GDP years.

Map: IBTrACS v04r01 main-track positions (UTC) over Natural Earth 1:10m coastlines.
Calendar: World Development Indicators reporting periods from code/b08_concordance.py."""
import datetime as dt

import gcdata as D
from gcparts import MON3, Strip, X, base_map, centroid, draw_track, map_height, scale_bar
from gcstyle import CW, INK, ML, MUTED, DARK, MID, PALE, T_BODY, T_NOTE, T_SMALL, SHADE, WHITE, W, Page, pct

SID = "2017260N12310"
EXT = (-70.6, -59.4, 14.25, 20.55)


def facts():
    e = D.events(); z = e[e.sid == SID].set_index("iso3"); out = {}
    for i in ("VIR", "PRI"):
        r = z.loc[i]; day = dt.date.fromisoformat(r.date)
        assert D.label_of(i, day) == r.rep and day.year == r.cal
        out[i] = dict(day=day, cal=int(r.cal), rep=int(r.rep), P64=float(r.P64), P34=float(r.P34), close=D.period(i, int(r.cal))[1])
    out["PRI"]["days"] = D.days_after_close("PRI", out["PRI"]["day"], out["PRI"]["cal"])
    assert out["VIR"]["day"] == out["PRI"]["day"] == dt.date(2017, 9, 20) and out["PRI"]["days"] == 82
    assert (out["VIR"]["rep"], out["PRI"]["rep"]) == (2017, 2018)
    return out


def blocks(iso, day, labels):
    """GDP years of an economy as calendar blocks, tagged by what each match does with the storm."""
    rep = D.label_of(iso, day); cal = day.year; out = []
    for L in labels:
        a, b = D.period(iso, L)
        kind = "both" if L == rep == cal else "storm" if L == rep else "picked" if L == cal else "plain"
        out.append(dict(start=a, end=b, label=L, kind=kind))
    return out


def label_blocks(S, bs, y, t0, t1, min_days=150):
    for b in bs:
        if min(X(b["end"]) + 1, X(t1)) - max(X(b["start"]), X(t0)) < min_days:
            continue
        strong = b["kind"] in ("storm", "both")
        S.label(b, y, f"GDP {b['label']}", fontsize=T_BODY + (0.6 if strong else 0), color=DARK if strong else MID if b["kind"] == "picked" else MUTED,
                fontweight="bold" if b["kind"] != "plain" else "normal")


def row_header(P, y_mid, width, marker, col, name, sub):
    hdr = P.frame(ML, y_mid - 0.2, width, 0.4)
    hdr.plot([0.055], [0.2 - 0.075], marker=marker, ms=6.2, mfc=col, mec=col, ls="none", clip_on=False)
    hdr.text(0.19, 0.2 - 0.03, name, fontsize=T_BODY, color=INK, fontweight="bold", va="baseline")
    hdr.text(0.19, 0.2 + 0.135, sub, fontsize=T_SMALL, color=MUTED, va="baseline")


def build():
    F = facts(); k = D.key_facts(); day = F["PRI"]["day"]
    P = Page(5.72)

    # ------------------------------------------------------------------ map
    mw = 3.45; mh = map_height(mw, EXT); top = 0.92
    ax = P.ax(ML, top, mw, mh); R = D.coasts()["MARIA"]
    base_map(ax, R, EXT, highlight={"PRI": dict(fc=SHADE, ec=MID, lw=0.9), "VIR": dict(fc=PALE, ec=DARK, lw=0.9)}, glon=(-70, -66, -62), glat=(16, 18, 20), lab_lon=(-66,), lon_side="top")
    t = D.tracks(); z = t[t.SID == SID]
    syn = draw_track(ax, z)
    for d, (ox, oy, ha) in {19: (-7, -8, "right"), 20: (-7, -8, "right"), 21: (7, 6, "left")}.items():
        r = syn[(syn.time.dt.day == d) & (syn.time.dt.hour == 0)].iloc[0]
        ax.annotate(f"{d} Sep, 00 UTC", (r.LON, r.LAT), xytext=(ox, oy), textcoords="offset points", fontsize=T_NOTE, color=INK, ha=ha, va="center", zorder=9)
    cp = centroid(R, "PRI", largest=True); cv = centroid(R, "VIR")
    ax.plot(*cp, marker="D", ms=6.2, mfc=MID, mec=WHITE, mew=0.9, zorder=10)
    ax.plot(*cv, marker="o", ms=6.4, mfc=DARK, mec=WHITE, mew=0.9, zorder=10)
    ax.annotate("Puerto Rico", cp, xytext=(-30, -25), textcoords="offset points", fontsize=T_BODY, color=MID, fontweight="bold", ha="center", va="center", zorder=9)
    ax.annotate("U.S. Virgin Islands", cv, xytext=(15, 21), textcoords="offset points", fontsize=T_BODY, color=DARK, fontweight="bold", ha="left", va="center", zorder=9,
                arrowprops=dict(arrowstyle="-", color=DARK, lw=0.6, shrinkA=1, shrinkB=4.5))
    for s, xy, ha in (("Dominica", (-61.12, 15.62), "left"), ("Dominican\nRepublic", (-69.55, 18.85), "center")):
        ax.text(*xy, s, fontsize=T_NOTE, color=MUTED, ha=ha, va="center", linespacing=1.1, zorder=4)
    ax.text(-67.3, 15.5, "Caribbean Sea", fontsize=T_SMALL, color=MUTED, style="italic", ha="center", va="center", zorder=4)
    ax.text(-61.7, 19.88, "Atlantic Ocean", fontsize=T_SMALL, color=MUTED, style="italic", ha="center", va="center", zorder=4)
    scale_bar(ax, -70.2, 14.62, 200, EXT)

    # ------------------------------------------------------------------ facts beside the map
    fx = ML + mw + 0.30; fw = W - 0.32 - fx; fa = P.frame(fx, top, fw, mh)

    def entry(y, marker, col, name, lines):
        fa.plot([0.055], [y - 0.045], marker=marker, ms=6.4, mfc=col, mec=col, ls="none", clip_on=False)
        fa.text(0.20, y, name, fontsize=T_BODY + 0.6, color=col, fontweight="bold", va="baseline")
        for j, s in enumerate(lines):
            fa.text(0.20, y + 0.19 * (j + 1), s, fontsize=T_SMALL, color=INK, va="baseline")
        return y + 0.19 * len(lines)

    when = f"{day.day} {MON3[day.month - 1]} {day.year}"
    y = entry(0.14, "o", DARK, "U.S. Virgin Islands", [f"Peak exposure on {when}", f"{pct(F['VIR']['P64'])} of residents exposed to 64-knot winds"])
    y = entry(y + 0.36, "D", MID, "Puerto Rico", [f"Peak exposure on {when}", f"{pct(F['PRI']['P64'])} of residents exposed to 64-knot winds"])
    y = mh - 0.21
    fa.plot([0.0, 0.34], [y - 0.035, y - 0.035], color=INK, lw=1.15, clip_on=False)
    fa.plot([0.06], [y - 0.035], "o", ms=4.0, mfc=INK, mec=WHITE, mew=0.6, clip_on=False); fa.plot([0.24], [y - 0.035], "o", ms=2.7, mfc=WHITE, mec=INK, mew=0.75, clip_on=False)
    fa.text(0.44, y, "Storm centre from IBTrACS, with dots", fontsize=T_NOTE, color=MUTED, va="baseline")
    fa.text(0.44, y + 0.165, "at 00, 06, 12 and 18 UTC", fontsize=T_NOTE, color=MUTED, va="baseline")

    # ------------------------------------------------------------------ aligned calendars
    hx = 1.57; tl = ML + hx; tw = CW - hx; t0, t1 = dt.date(2016, 7, 1), dt.date(2019, 1, 1)
    ttop = top + mh + 0.27; th = 1.86
    a = P.ax(tl, ttop, tw, th); a.set_ylim(th, 0); a.axis("off"); S = Strip(a, t0, t1, tw)
    yA, yB, h = 0.45, 1.21, 0.25
    bA = blocks("VIR", day, (2016, 2017, 2018)); bB = blocks("PRI", day, (2017, 2018, 2019))
    S.row(yA, h, bA); S.row(yB, h, bB)
    label_blocks(S, bA, yA - 0.085, t0, t1); label_blocks(S, bB, yB - 0.085, t0, t1)
    xs = S.storm(day, 0.20, yB + h + 0.105)
    a.plot([xs], [yA + h / 2], marker="o", ms=6.4, mfc=DARK, mec=WHITE, mew=0.9, zorder=8, ls="none")
    a.plot([xs], [yB + h / 2], marker="D", ms=6.2, mfc=MID, mec=WHITE, mew=0.9, zorder=8, ls="none")
    a.text(xs, 0.135, "20 September 2017", fontsize=T_BODY, color=INK, fontweight="bold", ha="center", va="baseline")
    cA = [b for b in bA if b["kind"] == "both"][0]; cB = [b for b in bB if b["kind"] == "picked"][0]
    a.text(cA["_x"][0], yA + h + 0.205, "Both matches assign Maria to GDP 2017", fontsize=T_SMALL, color=MID, ha="left", va="baseline", zorder=7,
           bbox=dict(fc=WHITE, ec="none", pad=1.2))
    xc = X(F["PRI"]["close"]) + 1; yb = yB + h + 0.105                     # bracket from the close of GDP 2017 to the storm day
    a.plot([xc, xc, xs], [yb - 0.05, yb, yb], color=INK, lw=0.7, zorder=6)
    a.text(xs + S.dx(5), yb + 0.03, f"{F['PRI']['days']} days", fontsize=T_SMALL, color=INK, ha="left", va="baseline", fontweight="bold")
    a.text(cB["_x"][0], yB + h + 0.33, f"The calendar match assigns Maria to GDP 2017. The reporting-period match assigns it to 2018.", fontsize=T_SMALL, color=MID, ha="left", va="baseline")
    row_header(P, ttop + yA + h / 2, hx, "o", DARK, "U.S. Virgin Islands", "calendar year")
    row_header(P, ttop + yB + h / 2, hx, "D", MID, "Puerto Rico", "year ends 30 June")

    # ------------------------------------------------------------------ note
    return P.save("fig_maria")


if __name__ == "__main__":
    build()
