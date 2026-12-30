"""Figure A5. Fit of the growth regression when the windows of all fiscal reporters are displaced."""
from common import *  # noqa: F403

S = table("offset_scan.csv", REF / "results")
SERIES = [("P64", "64-knot exposure", dict(color=DARK, ls="-", marker="o", mfc=DARK, ms=4.4)), ("D", "Damage index", dict(color=MUTED, ls=(0, (4, 2)), marker="s", mfc="white", ms=4.2))]
XL, XW, XR = .74, 5.10, (-12.4, 12.4)                   # plot left edge and width in inches, months shown
FULL, ZOOM = .004, 16.0                                 # inches per percentage point in the two panels
YR = (-.063, .081)


def change(index):
    """Percent change in the residual sum of squares of the split model from the documented windows."""
    z = S[S["index"] == index].set_index("months").rss_split; return 100 * (z / z[0] - 1)


def minima(z, tol=1e-6):
    """Displacements that share the lowest value, ties within a millionth of a percent."""
    return [int(m) for m in z.index[z <= z.min() + tol]]


def main():
    z = {k: change(k) for k, *_ in SERIES}; low = {k: minima(v) for k, v in z.items()}; assert low == {"P64": [3, 4], "D": [3, 4]}
    better = {k: int((v.drop(0) < 0).sum()) for k, v in z.items()}; assert better == {"P64": 10, "D": 17} and max(v.abs().max() for v in z.values()) < .0715
    top = 1.98; h = ZOOM * (YR[1] - YR[0])
    p = Page(top + h + 1.01)
    for y, t, u in ((.92, "(a) Full scale", "percent of the value with the documented windows"), (1.82, f"(b) Detail", "percent change from the documented windows")):
        p.text(M, y, t, size=HEAD, weight="bold"); p.text(M + text_width(t, HEAD, "bold") + .1, y, u, color=MUTED)
    a = p.axes(XL, 1.04, XW, FULL * 105, xlim=XR, ylim=(0, 105)); a.fill_between([-12, 12], 0, 100, color=PALE, lw=0)
    a.set_yticks([0, 100], ["0", "100"]); a.set_xticks([]); a.tick_params(length=0, pad=4); a.spines["left"].set_visible(False)
    b = p.axes(XL, top, XW, h, xlim=XR, ylim=YR); b.patch.set_alpha(0); b.spines["left"].set_visible(False); b.spines["bottom"].set_visible(False); b.tick_params(length=0, pad=4)
    b.set_xticks(range(-12, 13, 3), [signed(m, 0) for m in range(-12, 13, 3)]); b.set_yticks([-.04, -.02, 0, .02, .04, .06, .08], ["\u22120.04", "\u22120.02", "0", "+0.02", "+0.04", "+0.06", "+0.08"])
    b.grid(axis="y", color=GREY, lw=.5); b.set_axisbelow(True); b.axhline(0, color=MUTED, lw=.9, zorder=1)
    b.plot([0, 0], [-.040, .068], color=INK, lw=.8, ls=(0, (3, 2)), zorder=1); b.text(0, .0705, "documented windows", ha="center", va="bottom")
    for k, name, s in SERIES:
        a.plot(z[k].index, 100 + z[k], lw=1.4, color=s["color"], ls=s["ls"])
        b.plot(z[k].index, z[k], lw=1.5, mec=s["color"], mew=1.1, zorder=3, **s); b.text(12.55, z[k][12], name, va="center", color=s["color"], weight="bold")
        b.plot(low[k], z[k][low[k]], "o", ms=11, mfc="none", mec=INK, mew=1.1, zorder=5)
    b.text(3.5, -.0415, "Minimum for both series", ha="center", va="top", weight="bold"); b.text(3.5, -.0505, f"{signed(z['P64'].min(), 3)}% and {signed(z['D'].min(), 3)}%", ha="center", va="top", bbox=dict(fc="white", ec="none", pad=.4))
    for y, t in ((.0660, "at +6 months,"), (.0580, "June year ends"), (.0500, "shift to December")):
        b.text(5.75, y, t, ha="center", va="bottom", fontsize=NOTE, color=MUTED, bbox=dict(fc="white", ec="none", pad=.4))
    p.text(XL + XW / 2, top + h + .34, "Months by which the windows move, later to the right", ha="center")
    p.save("fig_offset")


if __name__ == "__main__":
    main()
