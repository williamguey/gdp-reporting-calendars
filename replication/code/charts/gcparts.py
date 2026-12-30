"""Building blocks shared by the map figures: coastline maps, storm tracks and aligned calendar strips."""
import datetime as dt

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle

from gcstyle import GREY, INK, MUTED, DARK, MID, PALE, T_NOTE, T_SMALL, SHADE, WHITE, cosd

COAST = MUTED
MONTHS = "JFMAMJJASOND"
MON3 = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def map_height(width, ext):
    """Height of a map of given width so that distances are true at the central latitude (plate carree, scaled)."""
    lon0, lon1, lat0, lat1 = ext
    return width * (lat1 - lat0) / ((lon1 - lon0) * cosd((lat0 + lat1) / 2))


def base_map(ax, rings, ext, highlight=None, glon=(), glat=(), east360=False, lab_lon=None, lab_lat=None, lat_side="right", lon_side="bottom"):
    """Sea in pale blue, land in white, coast and borders as thin lines. highlight: {ADM0_A3: dict(fc, ec, lw)}.

    Rings are Natural Earth exterior rings clipped to a window larger than ext, so the clip edges stay out of view.
    lab_lon and lab_lat choose which graticule lines are labelled (all by default)."""
    lon0, lon1, lat0, lat1 = ext; highlight = highlight or {}
    lab_lon = glon if lab_lon is None else lab_lon; lab_lat = glat if lab_lat is None else lab_lat
    ax.set_xlim(lon0, lon1); ax.set_ylim(lat0, lat1); ax.set_facecolor(PALE)
    for x in glon:
        ax.plot([x, x], [lat0, lat1], color=WHITE, lw=0.7, zorder=1)
    for y in glat:
        ax.plot([lon0, lon1], [y, y], color=WHITE, lw=0.7, zorder=1)
    plain = [np.asarray(r) for a, r in rings if a not in highlight]
    ax.add_collection(PolyCollection(plain, facecolors=WHITE, edgecolors=COAST, linewidths=0.35, zorder=2, joinstyle="round"))
    for a3, st in highlight.items():
        ps = [np.asarray(r) for a, r in rings if a == a3]
        ax.add_collection(PolyCollection(ps, facecolors=st.get("fc", WHITE), edgecolors=st.get("ec", COAST), linewidths=st.get("lw", 0.8), zorder=3, joinstyle="round"))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    def fmt_lon(x):
        v = x - 360 if (east360 and x > 180) else x
        return "180\u00b0" if abs(abs(v) - 180) < 1e-9 else f"{abs(v):g}\u00b0{'W' if v < 0 else 'E'}"
    for x in lab_lon:
        ax.annotate(fmt_lon(x), (x, lat0 if lon_side == "bottom" else lat1), xytext=(2.5, 2.5 if lon_side == "bottom" else -2.5), textcoords="offset points", fontsize=T_NOTE, color=MUTED,
                    ha="left", va="bottom" if lon_side == "bottom" else "top", zorder=4)
    for y in lab_lat:
        ax.annotate(f"{abs(y):g}\u00b0{'S' if y < 0 else 'N'}", (lon1 if lat_side == "right" else lon0, y), xytext=(-2.5 if lat_side == "right" else 2.5, 2.0), textcoords="offset points",
                    fontsize=T_NOTE, color=MUTED, ha="right" if lat_side == "right" else "left", va="bottom", zorder=4)


def centroid(rings, a3, largest=False):
    """Area-weighted centroid of an economy's rings in the window (of its largest ring if largest)."""
    acc = []
    for k, ring in rings:
        if k != a3:
            continue
        r = np.asarray(ring); x, y = r[:, 0], r[:, 1]; c = x[:-1] * y[1:] - x[1:] * y[:-1]; a = 0.5 * c.sum()
        if abs(a) < 1e-12:
            continue
        acc.append((abs(a), ((x[:-1] + x[1:]) * c).sum() / (6 * a), ((y[:-1] + y[1:]) * c).sum() / (6 * a)))
    if largest:
        a, cx, cy = max(acc)
        return cx, cy
    A = sum(a for a, _, _ in acc)
    return sum(a * x for a, x, _ in acc) / A, sum(a * y for a, _, y in acc) / A


def draw_track(ax, z, lon="LON", lw=1.15, z0=6, dot=2.7, dot00=4.0):
    """Line through every position in the file; open dots at 06, 12 and 18 UTC, filled dots at 00 UTC."""
    ax.plot(z[lon], z.LAT, color=INK, lw=lw, zorder=z0, solid_joinstyle="round", solid_capstyle="round")
    syn = z[(z.time.dt.hour % 6 == 0) & (z.time.dt.minute == 0)]
    a = syn[syn.time.dt.hour != 0]; b = syn[syn.time.dt.hour == 0]
    ax.plot(a[lon], a.LAT, "o", ms=dot, mfc=WHITE, mec=INK, mew=0.75, zorder=z0 + 1, ls="none")
    ax.plot(b[lon], b.LAT, "o", ms=dot00, mfc=INK, mec=WHITE, mew=0.6, zorder=z0 + 2, ls="none")
    return syn


def scale_bar(ax, lon, lat, km, ext, label=None):
    """Horizontal bar of km kilometres at the given latitude."""
    deg = km / (111.32 * cosd(lat)); dy = (ext[3] - ext[2]) * 0.012
    ax.plot([lon, lon + deg], [lat, lat], color=MUTED, lw=1.0, zorder=5, solid_capstyle="butt")
    for x in (lon, lon + deg):
        ax.plot([x, x], [lat, lat + dy], color=MUTED, lw=1.0, zorder=5)
    ax.text(lon + deg / 2, lat + dy * 1.6, label or f"{km} km", fontsize=T_NOTE, color=MUTED, ha="center", va="bottom", zorder=5)


# ---------------------------------------------------------------- calendar strips

def first_of_months(t0, t1):
    """First days of all months that start in [t0, t1]."""
    out = []; y, m = t0.year, t0.month
    if t0.day != 1:
        m += 1
        if m == 13:
            y, m = y + 1, 1
    while dt.date(y, m, 1) <= t1:
        out.append(dt.date(y, m, 1)); m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def X(d):
    """Horizontal coordinate of the start of a day."""
    return d.toordinal()


class Strip:
    """A row of month cells grouped into GDP years on a shared time axis.

    Axes: x in days (date ordinals), y in inches from the top of the axes."""

    def __init__(self, ax, t0, t1, width_in):
        self.ax, self.t0, self.t1 = ax, t0, t1; self.w = width_in
        self.ppd = width_in * 72 / (X(t1) - X(t0))           # points per day
        ax.set_xlim(X(t0), X(t1))

    def dx(self, pts):
        return pts / self.ppd

    def row(self, y, h, blocks, letters=True):
        """blocks: dicts with start, end (inclusive dates), label, kind in {'plain','storm','both','picked'}."""
        ax = self.ax; t0, t1 = self.t0, self.t1; p = 1 / 72
        for b in blocks:
            a = max(X(b["start"]), X(t0)); e = min(X(b["end"]) + 1, X(t1))
            if e <= a:
                continue
            k = b["kind"]; fc = {"plain": WHITE, "storm": PALE, "both": PALE, "picked": SHADE}[k]
            gap = self.dx(0.9)
            x0 = a + (gap if X(b["start"]) >= X(t0) else 0); x1 = e - (gap if X(b["end"]) + 1 <= X(t1) else 0)
            if k == "picked":
                ax.add_patch(Rectangle((x0, y), x1 - x0, h, fc=SHADE, ec="none", zorder=2))
                ax.add_patch(Rectangle((x0, y), x1 - x0, h, fc="none", ec=MID, lw=0, hatch="////", alpha=0.33, zorder=2.1))
            else:
                ax.add_patch(Rectangle((x0, y), x1 - x0, h, fc=fc, ec="none", zorder=2))
            # month separators and initials
            for m in first_of_months(b["start"], b["end"]):
                if X(m) > a + 1 and X(m) < e - 1:
                    ax.plot([X(m), X(m)], [y, y + h], color=WHITE if k != "plain" else GREY, lw=0.8 if k != "plain" else 0.5, zorder=2.5)
            if letters:
                ms = first_of_months(b["start"].replace(day=1), b["end"])
                for m in ms:
                    nxt = dt.date(m.year + (m.month == 12), m.month % 12 + 1, 1); c = (max(X(m), a) + min(X(nxt), e)) / 2
                    if X(nxt) <= a or X(m) >= e or (min(X(nxt), e) - max(X(m), a)) < 20:
                        continue
                    ax.text(c, y + h / 2, MONTHS[m.month - 1], fontsize=T_NOTE, color=MUTED if k == "plain" else INK, ha="center", va="center_baseline", zorder=3)
            # outline: open where the block continues beyond the axis
            ec = {"plain": GREY, "storm": DARK, "both": DARK, "picked": GREY}[k]; lw = {"plain": 0.6, "storm": 1.2, "both": 1.2, "picked": 0.6}[k]
            xs, ys = [], []
            left_open = X(b["start"]) < X(t0); right_open = X(b["end"]) + 1 > X(t1)
            if not left_open and not right_open:
                ax.add_patch(Rectangle((x0, y), x1 - x0, h, fc="none", ec=ec, lw=lw, zorder=4, joinstyle="miter"))
            else:
                pts = [(x0, y), (x1, y), (x1, y + h), (x0, y + h)]
                if left_open:
                    ax.plot([x0, x1, x1, x0], [y, y, y + h, y + h], color=ec, lw=lw, zorder=4, solid_joinstyle="miter")
                else:
                    ax.plot([x1, x0, x0, x1], [y, y, y + h, y + h], color=ec, lw=lw, zorder=4, solid_joinstyle="miter")
            if k in ("both", "picked"):                       # the year a calendar-year match uses
                o = 2.6; ax.add_patch(Rectangle((x0 - self.dx(o), y - o * p), x1 - x0 + 2 * self.dx(o), h + 2 * o * p, fc="none", ec=MID, lw=1.25, ls=(0, (3.2, 2.0)), zorder=5, joinstyle="round", clip_on=False))
            b["_x"] = (x0, x1)

    def label(self, b, y, text, **kw):
        x0, x1 = b["_x"]
        return self.ax.text((x0 + x1) / 2, y, text, ha="center", va="baseline", **kw)

    def storm(self, day, y0, y1, marker=None, ym=None, color=INK, ms=6.2):
        """Vertical line at the middle of the storm day, with an optional marker on a row."""
        x = X(day) + 0.5
        self.ax.plot([x, x], [y0, y1], color=INK, lw=1.0, zorder=6, solid_capstyle="butt")
        if marker:
            self.ax.plot([x], [ym], marker=marker, ms=ms, mfc=color, mec=WHITE, mew=0.9, zorder=7, ls="none", clip_on=False)
        return x

    def inside_label(self, b, y, h, avoid=None, size=T_NOTE):
        """Label of a GDP year inside its block, moved to the far side when a storm marker sits where it would go."""
        x0, x1 = b["_x"]; k = b["kind"]; txt = f"GDP {b['label']}"; w = self.dx(size * 0.62 * len(txt) + 6)
        if x1 - x0 < w * 1.05:
            return None
        xc = (x0 + x1) / 2; ha = "center"
        if avoid is not None and abs(avoid - xc) < w / 2 + self.dx(7):
            if avoid > xc:
                xc, ha = x0 + self.dx(5), "left"
            else:
                xc, ha = x1 - self.dx(5), "right"
        col = DARK if k in ("storm", "both") else MID if k == "picked" else MUTED
        fc = {"plain": WHITE, "storm": PALE, "both": PALE, "picked": SHADE}[k]
        return self.ax.text(xc, y + h / 2, txt, fontsize=size, color=col, fontweight="bold" if k != "plain" else "normal", ha=ha, va="center_baseline", zorder=3.5,
                            bbox=dict(fc=fc, ec="none", pad=1.0))

    def month_axis(self, y, label_months=(1, 7), tick=0.04):
        """Sparse month axis under the strips: a tick at each month, labels at the chosen months."""
        ax = self.ax
        for m in first_of_months(self.t0, self.t1):
            big = m.month in label_months
            if X(m) < X(self.t1):
                ax.plot([X(m), X(m)], [y, y + (tick * 1.6 if big else tick)], color=MUTED if big else GREY, lw=0.7 if big else 0.6, zorder=1, clip_on=False)
            if big and X(m) < X(self.t1) - 40:
                ax.text(X(m) + self.dx(2.5), y + 0.185, f"{MON3[m.month - 1]} {m.year}", fontsize=T_NOTE, color=MUTED, ha="left", va="baseline")

    def year_ruler(self, y, years, tick=0.045, long=True):
        """Calendar years under the strips: a rule with ticks at 1 January and the year centred in its visible span."""
        ax = self.ax; t0, t1 = self.t0, self.t1
        ax.plot([X(t0), X(t1)], [y, y], color=GREY, lw=0.6, zorder=1)
        for yr in years:
            a = max(X(dt.date(yr, 1, 1)), X(t0)); e = min(X(dt.date(yr + 1, 1, 1)), X(t1))
            if X(t0) < X(dt.date(yr, 1, 1)) < X(t1):
                ax.plot([a, a], [y - tick, y + tick], color=MUTED, lw=0.7, zorder=1)
            if e - a > 100:
                ax.text((a + e) / 2, y + 0.15, f"calendar year {yr}" if (long and e - a > 300) else str(yr), fontsize=T_NOTE, color=MUTED, ha="center", va="baseline")
