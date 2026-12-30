"""Figure 2. Australia: the same twelve months under the labels of four databases, winds of 34 knots or more.

Monthly profile: 198 storm-economy pairs of Australia with calendar year 1980 to 2019 (data/events_labeled.csv).
Labels: window rules in code/b08_concordance.py. Shares are checked against results/database_moved_share.csv."""
import datetime as dt

from matplotlib.patches import Rectangle

import gcdata as D
from gcparts import MONTHS, X, first_of_months
from gcstyle import CW, GREY, INK, ML, MUTED, DARK, MID, PALE, T_BODY, T_NOTE, T_SMALL, SHADE, WHITE, W, Page, text_width_in

DB = [("WDI 2026-12", "World Bank WDI", "December 2026"), ("IMF WEO 2026-12", "IMF WEO", "December 2026"),
      ("UN AMA 2026-12", "UN main aggregates", "December 2026"), ("PWT 11.0", "Penn World Table", "version 11.0")]
T0, T1, JAN = dt.date(2016, 7, 1), dt.date(2017, 7, 1), dt.date(2017, 1, 1)
DEBBIE = "2017082S14152"


def data():
    e = D.events(); z = e[(e.iso3 == "AUS") & e.cal.between(1980, 2019)].copy(); z["month"] = z.date.str[5:7].astype(int)
    tot = z.P34.sum(); by = z.groupby("month").P34.agg(["sum", "size"]).reindex(range(1, 13), fill_value=0)
    share = (by["sum"] / tot).to_dict(); n = by["size"].astype(int).to_dict()
    half = {"late": (float(z.P34[z.month >= 7].sum() / tot), int((z.month >= 7).sum())), "early": (float(z.P34[z.month <= 6].sum() / tot), int((z.month <= 6).sum()))}
    ref = D.read(D.RES / "database_moved_share.csv"); ref = ref[ref.iso3 == "AUS"].set_index("source")
    rules = {w[1]: w for w in D.WINDOWS if w[0] == "AUS" and w[4]}
    deb = e[(e.sid == DEBBIE) & (e.iso3 == "AUS")].iloc[0]; dday = dt.date.fromisoformat(deb.date); rows = []
    for src, name, vint in DB:
        w = rules[src]; dates = [dt.date.fromisoformat(q) for q in z.date]; lab = [D.under(w, q)[0] for q in dates]
        mv = [l != c for l, c in zip(lab, z.cal)]; sh = float(z.P34[mv].sum() / tot)
        later = sum(l > c for l, c in zip(lab, z.cal)); earlier = sum(l < c for l, c in zip(lab, z.cal))
        assert abs(sh - ref.share_P34[src]) < 1e-12 and later == ref.later[src] and earlier == ref.earlier[src] and len(z) == ref.events[src], src
        blocks = []
        for L in (2015, 2016, 2017, 2018):
            a, b = D.window(w, L)
            if b >= T0 and a < T1:
                blocks.append((L, a, b))
        rows.append(dict(src=src, name=name, vintage=vint, share=sh, later=later, earlier=earlier, blocks=blocks, debbie=D.under(w, dday)[0],
                         lab_late=D.under(w, dt.date(2016, 10, 15))[0], lab_early=D.under(w, dt.date(2017, 3, 15))[0]))
    assert [r["debbie"] for r in rows] == [2017, 2017, 2016, 2016] and dday == dt.date(2017, 3, 28)
    assert len(z) == 198 and abs(half["late"][0] - 0.058930677270824024) < 1e-12 and half["late"][1] == 30 and half["early"][1] == 168
    return dict(share=share, n=n, half=half, rows=rows, debbie=dict(day=dday, P34=float(deb.P34), P64=float(deb.P64)), total=float(tot), pairs=len(z))


def build():
    d = data(); P = Page(5.74)
    hx = 1.56; rc = 0.98; sl = ML + hx; sw = CW - hx - rc - 0.16; top = 0.92; H = 4.08
    a = P.ax(sl, top, sw, H); a.set_xlim(X(T0), X(T1)); a.set_ylim(H, 0); a.axis("off"); ppd = sw * 72 / (X(T1) - X(T0)); dx = lambda p: p / ppd
    ms = first_of_months(T0, T1 - dt.timedelta(days=1)); base = 1.18; scale = 0.98 / max(d["share"].values())
    xd = X(d["debbie"]["day"]) + 0.5
    # ---------------------------------------------------------------- monthly profile
    a.plot([X(T0), X(T1)], [base, base], color=INK, lw=0.8, zorder=3)
    for m in ms:
        nxt = dt.date(m.year + (m.month == 12), m.month % 12 + 1, 1); x0, x1 = X(m) + dx(1.6), X(nxt) - dx(1.6); v = d["share"][m.month]; xc = (x0 + x1) / 2
        if v > 0:
            a.add_patch(Rectangle((x0, base - max(v * scale, 0.012)), x1 - x0, max(v * scale, 0.012), fc=DARK, ec="none", zorder=2))
        s = "0" if v == 0 else "<0.1" if v < 0.001 else f"{100 * v:.1f}"
        a.text(xc, base - v * scale - 0.05, s, fontsize=T_NOTE, color=MUTED if v == 0 else INK, ha="center", va="baseline", zorder=6)
        a.text(xc, base + 0.15, MONTHS[m.month - 1], fontsize=T_SMALL, color=INK, ha="center", va="baseline")
        a.text(xc, base + 0.31, f"{d['n'][m.month]}", fontsize=T_NOTE, color=MUTED, ha="center", va="baseline")
    yb = base + 0.43
    for (xa, xb), (sh, n), lab in (((X(T0), X(JAN)), d["half"]["late"], "in July to December"), ((X(JAN), X(T1)), d["half"]["early"], "in January to June")):
        a.plot([xa + dx(2), xa + dx(2), xb - dx(2), xb - dx(2)], [yb - 0.04, yb, yb, yb - 0.04], color=MUTED, lw=0.7)
        a.text((xa + xb) / 2, yb + 0.165, f"{100 * sh:.1f}% {lab}", fontsize=T_SMALL, color=INK, ha="center", va="baseline", fontweight="bold")
    # ---------------------------------------------------------------- strips
    h = 0.23; y0 = base + 0.91; pitch = 0.37; ys = [y0 + i * pitch for i in range(5)]
    a.text(X(T0), y0 - 0.10, "GDP labels for July 2016 to June 2017", fontsize=T_NOTE, color=MUTED, ha="left", va="baseline")
    for (xa, xb, lab) in ((X(T0), X(JAN), "2016"), (X(JAN), xd, "2017")):                          # calendar year of the storm
        a.text((xa + xb) / 2, ys[0] + h / 2, lab, fontsize=T_SMALL, color=INK, ha="center", va="center_baseline", zorder=3)
    for xa, xb in ((X(T0), X(JAN)), (X(JAN), X(T1))):
        a.add_patch(Rectangle((xa + dx(0.9), ys[0]), xb - xa - dx(1.8), h, fc=WHITE, ec=GREY, lw=0.7, zorder=2))

    def pair(xc, y, L, status, fc):
        """GDP label, followed by the status when the label is not the storm's year, centred on xc."""
        s1 = f"GDP {L}"; w1 = text_width_in(P.fig, s1, T_SMALL, "bold") * 72; w2 = text_width_in(P.fig, status, T_SMALL) * 72 if status else 0; g = 5 if status else 0
        x = xc - dx((w1 + g + w2) / 2)
        a.text(x, y + h / 2, s1, fontsize=T_SMALL, color=DARK, fontweight="bold", ha="left", va="center_baseline", zorder=6)
        if status:
            a.text(x + dx(w1 + g), y + h / 2, status, fontsize=T_SMALL, color=MID, ha="left", va="center_baseline", zorder=6)

    for r, y in zip(d["rows"], ys[1:]):
        for (xa, xb, lab, cal) in ((X(T0), X(JAN), r["lab_late"], 2016), (X(JAN), X(T1), r["lab_early"], 2017)):     # fill by agreement with the storm's year
            same = lab == cal; a.add_patch(Rectangle((xa, y), xb - xa, h, fc=PALE if same else SHADE, ec="none", zorder=2))
            if cal == 2016:
                pair((xa + xb) / 2, y, lab, None if same else "a year later" if lab > cal else "a year earlier", None)
            else:
                pair((xa + xd) / 2, y, lab, None, None)
                if not same:
                    a.text(xd + dx(6), y + h / 2, "a year later" if lab > cal else "a year earlier", fontsize=T_SMALL, color=MID, ha="left", va="center_baseline", zorder=6)
        for L, s, e in r["blocks"]:                                                                       # frames of the GDP years, open where they run on
            xa, xb = max(X(s), X(T0)), min(X(e) + 1, X(T1)); lo, ro = X(s) < X(T0), X(e) + 1 > X(T1); g = dx(0.9)
            xa2, xb2 = xa + (0 if lo else g), xb - (0 if ro else g)
            if not lo and not ro:
                a.add_patch(Rectangle((xa2, y), xb2 - xa2, h, fc="none", ec=DARK, lw=1.2, zorder=5, joinstyle="miter"))
            elif lo:
                a.plot([xa2, xb2, xb2, xa2], [y, y, y + h, y + h], color=DARK, lw=1.2, zorder=5, solid_joinstyle="miter")
            else:
                a.plot([xb2, xa2, xa2, xb2], [y, y, y + h, y + h], color=DARK, lw=1.2, zorder=5, solid_joinstyle="miter")
    # Debbie, one real storm read down the five rows
    yl = ys[-1] + h + 0.075
    a.plot([xd, xd], [ys[0] + h / 2, yl], color=WHITE, lw=2.6, zorder=6.5); a.plot([xd, xd], [ys[0] + h / 2, yl], color=INK, lw=1.0, zorder=7)
    for y in ys:
        a.plot([xd], [y + h / 2], marker="o", ms=4.6, mfc=INK, mec=WHITE, mew=0.8, zorder=8)
    s1, s2 = "Cyclone Debbie", "28 March 2017"; w1 = text_width_in(P.fig, s1, T_SMALL, "bold") * 72; w2 = text_width_in(P.fig, s2, T_SMALL) * 72; x = xd - dx((w1 + 5 + w2) / 2)
    a.text(x, yl + 0.155, s1, fontsize=T_SMALL, color=INK, fontweight="bold", ha="left", va="baseline")
    a.text(x + dx(w1 + 5), yl + 0.155, s2, fontsize=T_SMALL, color=INK, ha="left", va="baseline")
    # ---------------------------------------------------------------- row headers and the share column
    P.text(ML, top + base - 0.215, "Share of exposure", size=T_BODY, weight="bold")
    P.text(ML, top + base - 0.05, "percent, by month", size=T_NOTE, color=MUTED)
    P.text(ML, top + base + 0.31, "Number of storms", size=T_NOTE, color=MUTED)
    P.text(ML, top + ys[0] + h / 2 - 0.03, "Calendar year", size=T_BODY, weight="bold"); P.text(ML, top + ys[0] + h / 2 + 0.135, "of the storm", size=T_NOTE, color=MUTED)
    rx = W - 0.32 - rc
    for j, s in enumerate(("Exposure with", "a label other than", "the storm's year")):
        P.text(rx, top + ys[0] - 0.14 + 0.16 * j, s, size=T_NOTE, color=MUTED)
    for r, y in zip(d["rows"], ys[1:]):
        P.text(ML, top + y + h / 2 - 0.03, r["name"], size=T_BODY, weight="bold")
        P.text(ML, top + y + h / 2 + 0.135, r["vintage"], size=T_NOTE, color=MUTED)
        if r["share"] > 0:
            P.text(rx, top + y + h / 2 - 0.03, f"{100 * r['share']:.1f}%", size=T_BODY + 0.6, color=MID, weight="bold")
            P.text(rx, top + y + h / 2 + 0.135, "labelled later" if r["later"] else "labelled earlier", size=T_NOTE, color=MID)
        else:
            P.text(rx, top + y + h / 2 + 0.035, "none", size=T_BODY, color=MUTED)
    dd = d["debbie"]
    assert abs(dd["P34"] - 0.011746) < 5e-6
    P.save("fig_australia")
    return d


if __name__ == "__main__":
    build()
