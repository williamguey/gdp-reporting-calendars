"""Helpers for the calendar figures. Coordinates are in inches from the upper left."""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import rcParams  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

from journal import INK, DARK, MID, SHADE, PALE, MUTED, GREY, FONT, save
WHITE="1"
W = 7.25                       # page width, inches
ML, MR = 0.32, 0.32            # fixed side margins, inches
CW = W - ML - MR               # content width
T_BODY, T_SMALL, T_NOTE = 9.8, 9.3, 9.0
DPI = 170


def setup():
    rcParams.update({
        "font.family": FONT, "font.size": T_BODY, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "text.color": INK, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.linewidth": 0.6, "figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "none",
        # unhinted text at the output resolution, so that widths measured for wrapping and the audit equal those of the PDF
        "text.hinting": "none", "text.hinting_factor": 1, "text.antialiased": True,
        "hatch.linewidth": 0.6, "hatch.color": MID, "lines.solid_capstyle": "butt", "figure.dpi": DPI,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "legend.frameon": False, "mathtext.default": "regular",
    })


class Page:
    """A page of fixed width. All positions are inches from the top-left corner."""

    def __init__(self, height):
        setup(); self.h = height; self.fig = plt.figure(figsize=(W, height)); self.skip = []

    def ax(self, left, top, width, height, **kw):
        a = self.fig.add_axes([left / W, 1 - (top + height) / self.h, width / W, height / self.h], **kw)
        return a

    def frame(self, left, top, width, height):
        """Invisible axes in inch units (origin top-left of the box, y down) for free drawing."""
        a = self.ax(left, top, width, height); a.set_xlim(0, width); a.set_ylim(height, 0); a.axis("off")
        return a

    def text(self, x, y, s, size=T_BODY, color=INK, ha="left", va="baseline", weight="normal", style="normal", **kw):
        return self.fig.text(x / W, 1 - y / self.h, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, fontstyle=style, **kw)

    def line(self, x0, y0, x1, y1, color=GREY, lw=0.6, **kw):
        self.fig.add_artist(plt.Line2D([x0 / W, x1 / W], [1 - y0 / self.h, 1 - y1 / self.h], color=color, lw=lw, **kw))

    def save(self, name):
        save(self.fig, name)


def text_width_in(fig, s, size, weight="normal"):
    """Rendered width of a string in inches."""
    t = fig.text(0, 0, s, fontsize=size, fontweight=weight)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi; t.remove()
    return w


def wrap(fig, s, size, width, weight="normal"):
    """Greedy line breaking by rendered width. Explicit newlines are kept."""
    out = []
    for para in s.split("\n"):
        line = ""
        for word in para.split(" "):
            trial = word if not line else line + " " + word
            if line and text_width_in(fig, trial, size, weight) > width:
                out.append(line); line = word
            else:
                line = trial
        out.append(line)
    return out


def pct(v, small="<0.1%"):
    """Percent with honest rounding for small shares."""
    p = 100 * v
    if p == 0:
        return "0%"
    if p >= 99.95:
        return "100%"
    if p >= 10:
        return f"{p:.0f}%"
    if p >= 0.1:
        return f"{p:.1f}%"
    return small


def nice_name(n):
    """Storm names as printed: capitalised, joined names kept."""
    return "\u2013".join(p.capitalize() for p in n.split(":"))


def cosd(x):
    return math.cos(math.radians(x))
