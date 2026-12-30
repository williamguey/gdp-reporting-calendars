"""Compact panels for coefficients, timing weights and reporting dates."""
import sys

sys.dont_write_bytecode = True
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.font_manager import FontProperties, findfont  # noqa: E402
from matplotlib.ft2font import FT2Font, LoadFlags  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from journal import INK, DARK, MID, SHADE, PALE, MUTED, GREY, FONT, save, ROOT as REF, RES as DATA
W, M = 7.25, 0.17                                        # page width and side margin, inches
HEAD, BODY, NOTE = 10.4, 9.5, 8.9
plt.rcParams["font.size"]=BODY
MARK = {"reporting": dict(color=DARK, marker="o", mfc=DARK, ms=4.8), "calendar": dict(color=MID, marker="D", mfc="white", ms=4.3), "difference": dict(color=INK, marker="s", mfc=INK, ms=4.3)}


@lru_cache
def _face(weight):
    f = FT2Font(findfont(FontProperties(family=FONT, weight=weight))); f.set_size(100, 72); return f


def text_width(s, size=BODY, weight="normal"):
    """Width of a line of text in inches, from the unhinted advance widths of the font at 100 points."""
    f = _face(weight); f.set_text(s, 0, flags=LoadFlags.NO_HINTING); return f.get_width_height()[0] / 64 / 100 * size / 72


class Page:
    """A page measured in inches from the top left corner."""

    def __init__(self, height):
        self.h = height; self.fig = plt.figure(figsize=(W, height))

    def text(self, x, y, s, size=BODY, **kw):
        return self.fig.text(x / W, 1 - y / self.h, s, fontsize=size, **{"va": "baseline", "ha": "left", **kw})

    def axes(self, x, y, w, h, **kw):
        return self.fig.add_axes((x / W, 1 - (y + h) / self.h, w / W, h / self.h), **kw)

    def rule(self, x0, x1, y, color=GREY, lw=.8, **kw):
        self.fig.add_artist(Line2D([x0 / W, x1 / W], [1 - y / self.h] * 2, color=color, lw=lw, **kw))

    def block(self, x, y, w, h, **kw):
        self.fig.add_artist(Rectangle((x / W, 1 - (y + h) / self.h), w / W, h / self.h, transform=self.fig.transFigure, **{"lw": 0, "zorder": -5, **kw}))

    def mark(self, x, y, kind):
        """A key symbol with its short interval, drawn exactly as in the panels."""
        s = MARK[kind]; self.rule(x - .1, x + .1, y, color=s["color"], lw=1.1)
        self.fig.add_artist(Line2D([x / W], [1 - y / self.h], marker=s["marker"], ms=s["ms"], mfc=s["mfc"], mec=s["color"], mew=1.0, ls="none", zorder=6))

    def save(self, name):
        save(self.fig, name)


def bar(ax, x, h, w, kind, **kw):
    """Solid for the reporting-period match, hatched grey for the calendar-year match."""
    s = dict(fc=DARK, ec=DARK) if kind == "reporting" else dict(fc=SHADE, ec=MID, hatch="////")
    ax.add_patch(Rectangle((x - w / 2, 0), w, h, **{"lw": 1.1, "zorder": 3, "joinstyle": "miter", **s, **kw}))


def interval(ax, y, b, lo, hi, kind, **kw):
    """Point and 95 percent interval on a horizontal scale."""
    s = MARK[kind]; ax.plot([lo, hi], [y, y], color=s["color"], lw=kw.get("lw", 1.15), zorder=3, solid_capstyle="butt")
    ax.plot([b], [y], ls="none", marker=s["marker"], ms=kw.get("ms", s["ms"]), mfc=kw.get("mfc", s["mfc"]), mec=s["color"], mew=1.0, zorder=4)


def signed(v, digits=2, plus=True):
    """Number with a true minus sign; plain zero when it rounds to zero."""
    t = f"{abs(v):.{digits}f}"
    return t if float(t) == 0 else ("\u2212" if v < 0 else "+" if plus else "") + t


def table(name, folder=None):
    return pd.read_csv((folder or DATA) / name, keep_default_na=False, na_values=[""])
