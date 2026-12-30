"""Figure 3. Year-end against storm season: every hurricane-force pair of the fiscal reporters, by calendar month.

One dot is one storm in one economy (P64 > 0, sample scope of code/d02_incidence.py). Dot area is the share of the
economy's population in winds of 64 knots or more. Shaded months are those in which the reporting-period label differs
from the calendar year. Samoa is split at its change of reporting year."""
import datetime as dt

import numpy as np
from matplotlib.collections import EllipseCollection
from matplotlib.patches import Circle, Rectangle

import gcdata as D
from gcstyle import CW, GREY, INK, ML, MUTED, MID, T_BODY, T_NOTE, T_SMALL, SHADE, WHITE, W, Page, text_width_in

K_PT = 8.6          # diameter in points of a dot for the whole population
FLOOR = 1.7         # smallest diameter drawn (shares below about 4 percent)
GAP = 0.75          # space between dots in a cell, points
GROUPS = [("Year ends 30 June", ["PRI", "TON", "WSM", "BGD", "PAK", "AUS"]), ("Year ends 30 September", ["HTI", "FSM", "PLW"]),
          ("Year ends 31 March", ["MMR", "IND"]), ("Calendar year", ["WSM0"])]
HGT = {"PRI": 0.34, "TON": 0.26, "AUS": 0.23}; ROW = 0.21; HEAD = 0.19


def diam(v):
    return max(FLOOR, K_PT * np.sqrt(v))


def pack(radii, squash=1.45):
    """Greedy circle packing around the origin, largest first, preferring wide over tall clusters. Returns centres."""
    r = sorted(radii, reverse=True); pos = []
    for k, rk in enumerate(r):
        if k == 0:
            pos.append((0.0, 0.0)); continue
        cand = []
        for i in range(k):
            for ang in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                cand.append((pos[i][0] + (r[i] + rk + GAP) * np.cos(ang), pos[i][1] + (r[i] + rk + GAP) * np.sin(ang)))
            for j in range(i + 1, k):
                d1, d2 = r[i] + rk + GAP, r[j] + rk + GAP; dx, dy = pos[j][0] - pos[i][0], pos[j][1] - pos[i][1]; d = np.hypot(dx, dy)
                if d == 0 or d > d1 + d2 or d < abs(d1 - d2):
                    continue
                a = (d1 ** 2 - d2 ** 2 + d ** 2) / (2 * d); hh = np.sqrt(max(d1 ** 2 - a ** 2, 0)); mx, my = pos[i][0] + a * dx / d, pos[i][1] + a * dy / d
                cand += [(mx + hh * dy / d, my - hh * dx / d), (mx - hh * dy / d, my + hh * dx / d)]
        best = None
        for c in cand:
            if all(np.hypot(c[0] - p[0], c[1] - p[1]) >= r[i] + rk + GAP - 1e-7 for i, p in enumerate(pos)):
                cost = c[0] ** 2 + (squash * c[1]) ** 2
                if best is None or cost < best[0] - 1e-9:
                    best = (cost, c)
        pos.append(best[1])
    xy = np.array(pos); rr = np.array(r)
    cx = ((xy[:, 0] - rr).min() + (xy[:, 0] + rr).max()) / 2; cy = ((xy[:, 1] - rr).min() + (xy[:, 1] + rr).max()) / 2
    return xy - [cx, cy]


def rows():
    """Pairs of the fiscal reporters with P64 > 0, the months that change label, and totals. Checked against results."""
    m = D.scope(); f = m[m.fiscal_reporter & (m.P64 > 0)].copy()
    f["row"] = np.where((f.iso3 == "WSM") & f.cal_regime, "WSM0", f.iso3)
    tot_moved = f.P64[f.moved].sum(); out = {}
    for key, z in f.groupby("row"):
        iso = key[:3]; yr = 1990 if key == "WSM0" else 2010
        lab = {mth: D.label_of(iso, dt.date(yr, mth, 15)) - yr for mth in range(1, 13)}
        band = [mth for mth in range(1, 13) if lab[mth] != 0]; sign = {lab[mth] for mth in band}
        assert len(sign) <= 1 and all((r.month in band) == bool(r.moved) for r in z.itertuples()), key
        out[key] = dict(iso=iso, pairs=z, band=band, sign=(sign.pop() if sign else 0), n=len(z), n_moved=int(z.moved.sum()), total=float(z.P64.sum()), moved=float(z.P64[z.moved].sum()),
                        share=float(z.P64[z.moved].sum() / tot_moved))
    T = dict(n=len(f), n_moved=int(f.moved.sum()), total=float(f.P64.sum()), moved=float(tot_moved), none=sorted(set(m.iso3[m.fiscal_reporter]) - set(f.iso3)))
    ref = D.read(D.RES / "incidence_by_economy.csv").set_index("iso3")
    for key, r in out.items():
        if key[:3] != "WSM":
            assert r["n"] == ref.n_P64[key] and r["n_moved"] == ref.n_moved_P64[key] and abs(r["share"] - ref.share_moved_P64[key]) < 1e-9, key
    assert out["WSM"]["n"] + out["WSM0"]["n"] == ref.n_P64["WSM"] and abs(out["WSM"]["share"] - ref.share_moved_P64["WSM"]) < 1e-9
    assert T["n"] == 151 and T["n_moved"] == 34 and abs(T["moved"] / T["total"] - 0.6092132351603073) < 1e-9
    return out, T


def build():
    R, T = rows(); k = D.key_facts(); nm = D.econ_names(); nm["WSM"] = "Samoa from 2004"; nm["WSM0"] = "Samoa to 1999"
    P = Page(6.00)
    gx = ML + 1.44; mw = 0.262; gw = 12 * mw; top = 1.27; right = W - 0.32
    px = gx + gw + 0.48; sx = 6.30; bx = 6.36; bscale = (right - bx) / 0.70
    total_h = sum(HEAD + sum(HGT.get(r, ROW) for r in rs) for _, rs in GROUPS)
    a = P.ax(0, top, W, total_h); a.set_xlim(0, W); a.set_ylim(total_h, 0); a.axis("off")
    # column headers
    for i, s in enumerate("JFMAMJJASOND"):
        P.text(gx + (i + 0.5) * mw, top - 0.07, s, size=T_SMALL, color=INK, ha="center")
    for j, s in enumerate(("Pairs that", "change label")):
        P.text(px, top - 0.235 + 0.165 * j, s, size=T_NOTE, color=MUTED, ha="center")
    for j, s in enumerate(("Share of all", "exposure that", "changes label")):
        P.text(5.90, top - 0.40 + 0.165 * j, s, size=T_NOTE, color=MUTED, ha="left")
    y = 0.0; pts = 1 / 72; xs, ys, ds, cs = [], [], [], []
    for title, rs in GROUPS:
        gh = sum(HGT.get(r, ROW) for r in rs); y0 = y + HEAD; r0 = R[rs[0]]; band = r0["band"]
        a.text(ML, y + 0.135, title, fontsize=T_SMALL, color=INK, fontweight="bold", ha="left", va="baseline")
        a.plot([ML, right], [y0, y0], color=GREY, lw=0.6, zorder=1)
        if band:
            bx0, bx1 = gx + (band[0] - 1) * mw, gx + band[-1] * mw
            a.add_patch(Rectangle((bx0, y0), bx1 - bx0, gh, fc=SHADE, ec="none", zorder=0))
            later = r0["sign"] > 0; edge = bx0 if later else bx1
            txt = "label one year later" if later else "label one year earlier"
            a.text(bx1 if later and len(band) < 5 else (bx0 + bx1) / 2 if later else bx0 + 0.05, y + 0.135, txt, fontsize=T_NOTE, color=MID, va="baseline",
                   ha="right" if later and len(band) < 5 else "center" if later else "left")
            if not any((R[q]["pairs"].month.isin(band)).any() for q in rs):          # shaded months without a single storm
                a.text((bx0 + bx1) / 2, y0 + gh / 2, "no storms", fontsize=T_NOTE, color=MUTED, ha="center", va="center_baseline", zorder=5,
                       bbox=dict(fc=SHADE, ec="none", pad=1.5))
        else:
            edge = gx + gw
            a.text(gx + gw, y + 0.135, "no month changes label", fontsize=T_NOTE, color=MUTED, ha="right", va="baseline")
        for i in range(13):                                   # light month boundaries, white over the shaded months
            xv = gx + i * mw; inb = bool(band) and (gx + (band[0] - 1) * mw - 1e-6 < xv < gx + band[-1] * mw + 1e-6)
            a.plot([xv, xv], [y0, y0 + gh], color=WHITE if inb else GREY, lw=0.6 if inb else 0.4, zorder=0.5)
        a.plot([edge, edge], [y0 - 0.025, y0 + gh + 0.025], color=INK, lw=1.5, zorder=3, solid_capstyle="butt")
        yy = y0
        for key in rs:
            r = R[key]; h = HGT.get(key, ROW); yc = yy + h / 2
            assert r["band"] == band, key
            a.text(gx - 0.09, yc, nm[key], fontsize=T_BODY, color=INK, ha="right", va="center_baseline")
            if key != rs[-1]:
                a.plot([gx, gx + gw], [yy + h, yy + h], color=GREY, lw=0.4, zorder=0.6)
            for mth, z in r["pairs"].groupby("month"):
                d = np.array(sorted((diam(v) for v in z.P64), reverse=True)); mv = bool(z.moved.iloc[0])
                xy = pack(list(d / 2), squash=1.0 if h > 0.3 else 1.45); cx = gx + (mth - 0.5) * mw
                assert (np.abs(xy[:, 1]) + d / 2).max() * pts <= h / 2 + 0.01, (key, mth, (np.abs(xy[:, 1]) + d / 2).max())
                for (qx, qy), dd in zip(xy, d):
                    xs.append(cx + qx * pts); ys.append(yc + qy * pts); ds.append(dd * pts); cs.append(MID if mv else INK)
            a.text(px, yc, f"{r['n_moved']} of {r['n']}", fontsize=T_SMALL, color=INK if r["n_moved"] else MUTED, ha="center", va="center_baseline")
            if r["moved"] > 0:
                sh = 100 * r["share"]; s = f"{sh:.1f}%" if sh >= 0.1 else f"{sh:.2f}%"
                a.text(sx, yc, s, fontsize=T_SMALL, color=INK, ha="right", va="center_baseline")
                a.add_patch(Rectangle((bx, yc - 0.05), max(r["share"] * bscale, 0.007), 0.10, fc=MID, ec="none", zorder=2))
            else:
                a.text(sx, yc, "0", fontsize=T_SMALL, color=MUTED, ha="right", va="center_baseline")
            yy += h
        y = y0 + gh
    a.add_collection(EllipseCollection(ds, ds, 0, units="x", offsets=np.c_[xs, ys], offset_transform=a.transData, facecolors=cs, edgecolors="none", zorder=4))
    assert len(ds) == T["n"] and sum(c == MID for c in cs) == T["n_moved"]

    # totals
    yb = top + total_h
    P.line(ML, yb, right, yb, color=INK, lw=0.8)
    P.text(gx - 0.09, yb + 0.185, "15 fiscal reporters", size=T_BODY, weight="bold", ha="right")
    P.text(gx + 0.04, yb + 0.185, f"{100 * T['moved'] / T['total']:.1f}% of their exposure changes label", size=T_SMALL)
    P.text(px, yb + 0.185, f"{T['n_moved']} of {T['n']}", size=T_SMALL, weight="bold", ha="center")
    P.text(sx, yb + 0.185, "100%", size=T_SMALL, weight="bold", ha="right")
    # keys: size, then colour
    ky = yb + 0.45; kf = P.frame(ML, ky - 0.13, CW, 0.26); x = 0.0

    def put(s, gap=0.14):
        nonlocal x
        kf.text(x, 0.165, s, fontsize=T_NOTE, color=MUTED, va="baseline"); x += text_width_in(P.fig, s, T_NOTE) + gap

    def dot(v, col=INK, gap=0.05, shade=False):
        nonlocal x
        d = diam(v) * pts
        if shade:
            kf.add_patch(Rectangle((x - 0.045, 0.02), d + 0.09, 0.22, fc=SHADE, ec="none"))
        kf.add_patch(Circle((x + d / 2, 0.13), d / 2, fc=col, ec="none")); x += d + gap + (0.03 if shade else 0)

    put("Population exposed", 0.16)
    for v, s in ((1.0, "100%"), (0.25, "25%"), (0.02, "under 4%")):
        dot(v); put(s)
    x += 0.22; dot(0.25); put("Same label", 0.2); dot(0.25, MID, shade=True); put("Label changes")
    nn = D.econ_names(); none = [nn[i] for i in T["none"]]; pan = D.panel(); n_cal = int(pan.iso3.nunique() - pan.groupby("iso3").fy.any().sum())
    assert n_cal == 77 and len(R) - 1 + len(none) == 15
    P.save("fig_moved")
    return R, T


if __name__ == "__main__":
    build()
