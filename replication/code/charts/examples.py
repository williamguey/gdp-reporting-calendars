"""Figure A3. Two further worked examples: Sidr (India and Bangladesh, November 2007) and Evan (Fiji and Samoa, December 2012).

Both economies of each pair have non-zero 64-knot exposure in data/events_labeled.csv."""
import datetime as dt

import numpy as np

import gcdata as D
from gcparts import MON3, Strip, X, base_map, centroid, draw_track, scale_bar
from gcstyle import CW, GREY, INK, ML, MUTED, DARK, MID, PALE, T_BODY, T_NOTE, T_SMALL, SHADE, WHITE, W, Page, cosd, pct

CASES = [
    dict(name="SIDR", sid="2007314N10093", title="Sidr, November 2007", stays="IND", moves="BGD", t0=dt.date(2006, 7, 1), t1=dt.date(2008, 7, 1),
         lon=(83.3, 96.4), latc=21.15, conv={"IND": "year April to March", "BGD": "year July to June"}, labels={"IND": (2006, 2007, 2008), "BGD": (2007, 2008)},
         glon=(86, 90, 94), glat=(18, 20, 22, 24), lab_lat=(20, 24), lab_lon=(86, 90, 94), lat_side="left", east=False),
    dict(name="EVAN", sid="2012346S14180", title="Evan, December 2012", stays="FJI", moves="WSM", t0=dt.date(2011, 7, 1), t1=dt.date(2013, 7, 1),
         lon=(174.9, 191.4), latc=-16.2, conv={"FJI": "calendar year", "WSM": "year July to June"}, labels={"FJI": (2011, 2012, 2013), "WSM": (2012, 2013)},
         glon=(175, 180, 185, 190), glat=(-20, -15), lab_lat=(-20, -15), lab_lon=(175, 180, 190), lat_side="left", east=True),
]


def facts(c):
    e = D.events(); z = e[e.sid == c["sid"]].set_index("iso3"); out = {}
    for i in (c["stays"], c["moves"]):
        r = z.loc[i]; day = dt.date.fromisoformat(r.date)
        assert D.label_of(i, day) == r.rep and day.year == r.cal and r.P64 > 0, (i, r)
        out[i] = dict(day=day, cal=int(r.cal), rep=int(r.rep), P64=float(r.P64), close=D.period(i, int(r.cal))[1])
    assert out[c["stays"]]["rep"] == out[c["stays"]]["cal"] and out[c["moves"]]["rep"] == out[c["moves"]]["cal"] + 1
    out[c["moves"]]["days"] = D.days_after_close(c["moves"], out[c["moves"]]["day"], out[c["moves"]]["cal"])
    return out


def blocks(iso, day, labels):
    rep = D.label_of(iso, day); cal = day.year; out = []
    for L in labels:
        a, b = D.period(iso, L)
        out.append(dict(start=a, end=b, label=L, kind="both" if L == rep == cal else "storm" if L == rep else "picked" if L == cal else "plain"))
    return out


def build():
    P = Page(5.88); nm = D.econ_names()
    cw = (CW - 0.25) / 2; mh = 2.02; mtop = 1.20; t = D.tracks(); C = D.coasts(); checks = {}
    for j, c in enumerate(CASES):
        x0 = ML + j * (cw + 0.25); F = facts(c); checks[c["name"]] = F
        P.text(x0, mtop - 0.10, c["title"], size=T_BODY + 0.8, weight="bold")
        # ---------------------------------------------------------------- map
        span = mh / cw * (c["lon"][1] - c["lon"][0]) * cosd(c["latc"]); ext = (c["lon"][0], c["lon"][1], c["latc"] - span / 2, c["latc"] + span / 2)
        ax = P.ax(x0, mtop, cw, mh); R = C[c["name"]]
        hi = {c["stays"]: dict(fc=WHITE, ec=DARK, lw=0.75), c["moves"]: dict(fc=SHADE, ec=MID, lw=0.9)}
        base_map(ax, R, ext, highlight=hi, glon=c["glon"], glat=c["glat"], east360=c["east"], lab_lat=c["lab_lat"], lab_lon=c["lab_lon"], lat_side=c["lat_side"], lon_side="top")
        z = t[t.SID == c["sid"]].copy(); z["lon"] = np.where((z.LON < 0) & c["east"], z.LON + 360, z.LON)
        syn = draw_track(ax, z, lon="lon", lw=1.1, dot=2.5, dot00=3.8); s00 = syn[syn.time.dt.hour == 0]

        def date(d, off, ha="left", va="center"):
            r = s00[s00.time.dt.day == d].iloc[0]
            ax.annotate(f"{d} {MON3[r.time.month - 1]}", (r.lon, r.LAT), xytext=off, textcoords="offset points", fontsize=T_NOTE, color=INK, ha=ha, va=va, zorder=9)

        def place(iso, xy, col, ha="left", leader=None):
            f = F[iso]; ax.text(xy[0], xy[1], nm[iso], fontsize=T_BODY, color=col, fontweight="bold", ha=ha, va="baseline", zorder=9)
            dy = 0.158 / (mh / span)
            ax.text(xy[0], xy[1] - dy, f"peak {f['day'].day} {MON3[f['day'].month - 1]}", fontsize=T_NOTE, color=INK, ha=ha, va="baseline", zorder=9)
            if leader:
                ax.plot([leader[0][0], leader[1][0]], [leader[0][1], leader[1][1]], color=col, lw=0.6, zorder=8)

        if c["name"] == "SIDR":
            date(15, (-6, 0), "right"); date(16, (7, 3), "left")
            place("IND", (84.45, 22.75), DARK); place("BGD", (89.5, 19.4), MID)
            ax.text(94.75, 21.9, "Myanmar", fontsize=T_NOTE, color=MUTED, ha="center", va="center", zorder=4)
            ax.text(86.95, 18.85, "Bay of Bengal", fontsize=T_SMALL, color=MUTED, style="italic", ha="center", va="center", zorder=4)
            scale_bar(ax, 84.05, 17.62, 300, ext)
        else:
            for d, off, ha in ((11, (0, -9), "center"), (12, (0, -9), "center"), (13, (5, -8), "left"), (15, (0, 8), "center"), (16, (-6, 6), "right"), (17, (-7, 0), "right"), (18, (-7, 0), "right")):
                date(d, off, ha)
            cs = centroid(R, "WSM"); cf = centroid(R, "FJI", largest=True)
            ax.plot(*cs, marker="D", ms=5.6, mfc=MID, mec=WHITE, mew=0.8, zorder=10); ax.plot(*cf, marker="o", ms=5.8, mfc=DARK, mec=WHITE, mew=0.8, zorder=10)
            place("WSM", (186.9, -16.0), MID); place("FJI", (178.75, -19.95), DARK)
            ax.text(184.2, -19.9, "Tonga", fontsize=T_NOTE, color=MUTED, ha="right", va="center", zorder=4)
            ax.text(190.25, -13.2, "American\nSamoa", fontsize=T_NOTE, color=MUTED, ha="center", va="center", zorder=4, linespacing=1.1)
            scale_bar(ax, 187.3, -20.55, 300, ext)

        # ---------------------------------------------------------------- aligned calendars
        ttop = mtop + mh + 0.36; th = 1.70
        a = P.ax(x0, ttop, cw, th); a.set_ylim(th, 0); a.axis("off"); S = Strip(a, c["t0"], c["t1"], cw); h = 0.24
        for r, iso in enumerate((c["stays"], c["moves"])):
            f = F[iso]; y = 0.21 + r * 0.76; bs = blocks(iso, f["day"], c["labels"][iso]); S.row(y, h, bs, letters=False)
            xs = X(f["day"]) + 0.5; mk, col = ("o", DARK) if iso == c["stays"] else ("D", MID)
            for b in bs:
                S.inside_label(b, y, h, avoid=xs)
            a.plot([xs, xs], [y - 0.035, y + h + 0.035], color=INK, lw=0.9, zorder=6)
            a.plot([xs], [y + h / 2], marker=mk, ms=5.6, mfc=col, mec=WHITE, mew=0.8, zorder=8, ls="none")
            # header line
            a.plot([X(c["t0"]) + S.dx(4)], [y - 0.125], marker=mk, ms=5.6, mfc=col, mec=col, ls="none", clip_on=False)
            tn = a.text(X(c["t0"]) + S.dx(12), y - 0.085, nm[iso], fontsize=T_BODY, color=INK, fontweight="bold", ha="left", va="baseline")
            P.fig.canvas.draw(); bb = tn.get_window_extent(P.fig.canvas.get_renderer()); wname = bb.width / P.fig.dpi * 72
            a.text(X(c["t0"]) + S.dx(12 + wname + 6), y - 0.085, c["conv"][iso], fontsize=T_NOTE, color=MUTED, ha="left", va="baseline")
            a.text(X(c["t1"]), y - 0.085, f"{pct(f['P64'])} of population", fontsize=T_NOTE, color=INK, ha="right", va="baseline")
            # what the calendar-year match uses
            pk = [b for b in bs if b["kind"] in ("both", "picked")][0]; yn = y + h + 0.165
            a.text(pk["_x"][0], yn, "calendar-year match", fontsize=T_NOTE, color=MID, ha="left", va="baseline")
            if iso == c["moves"]:
                xc = X(f["close"]) + 1; yb = y + h + 0.085
                a.plot([xc, xc, xs], [yb - 0.045, yb, yb], color=INK, lw=0.7, zorder=6)
                a.text(xs + S.dx(4), yn, f"{f['days']} days", fontsize=T_NOTE, color=INK, ha="left", va="baseline", fontweight="bold")
        S.month_axis(0.21 + 0.76 + h + 0.235)

    # key under the maps
    ky = mtop + mh + 0.165; k = P.frame(ML, ky - 0.1, CW, 0.2)
    k.plot([0.0, 0.42], [0.065, 0.065], color=INK, lw=1.1, clip_on=False)
    k.plot([0.09], [0.065], "o", ms=3.8, mfc=INK, mec=WHITE, mew=0.6, clip_on=False); k.plot([0.30], [0.065], "o", ms=2.5, mfc=WHITE, mec=INK, mew=0.75, clip_on=False)
    k.text(0.52, 0.1, "Storm centre from IBTrACS. Filled dots with dates at 00 UTC, open dots at 06, 12 and 18 UTC.", fontsize=T_NOTE, color=MUTED, va="baseline")
    P.save("fig_examples")
    return checks


if __name__ == "__main__":
    build()
