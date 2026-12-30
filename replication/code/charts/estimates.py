"""Figure 5. Estimates under both matches and their paired difference, on one scale."""
from common import *  # noqa: F403

import json
from journal import RES

MARK["adjusted"]=dict(color=MID, marker="s", mfc="white", ms=4.3)


def data():
    versions=[table("jackknife_"+k+"P64.csv").set_index(["group","match","term"]) for k in ("","adjusted_")]
    records=[]
    for group,_,_ in BLOCKS:
        for term,_ in ROWS:
            row=dict(group=group,term=term)
            for key,match in [("reporting","reporting"), ("calendar","calendar"),
                              ("difference","calendar - reporting"), ("adjusted","calendar - reporting")]:
                item=versions[int(key=="adjusted")].loc[(group,match,term)]
                se=item.se_jackknife if group=="fiscal" else item.se
                row["b_"+key]=item.b
                row["low_"+key]=item.b-1.96*se
                row["high_"+key]=item.b+1.96*se
                lim=XD if key in ("difference","adjusted") else XE
                assert lim[0] <= row["low_"+key] <= row["high_"+key] <= lim[1]
            records.append(row)
    return pd.DataFrame(records).set_index(["group","term"])

ROWS = [("k=-2", "2 years before"), ("k=-1", "1 year before"), ("k=0", "Storm\u2019s year"), ("k=1", "1 year after"), ("k=2", "2 years after"), ("k=3", "3 years after"), ("sum0to3", "Sum, years 0 to 3")]
BLOCKS = [("pooled", "All 92 economies", "one set of coefficients, 64 economies with exposure"), ("fiscal", "15 fiscal reporters", "separate coefficients in the same regression, 11 with exposure")]
U = .144                                                # inches per log point, in every panel
XE, XD = (-6.7, 13.2), (-8.4, 7.5)
LE, GAP = 1.52, .32; LD = LE + U * (XE[1] - XE[0]) + GAP
STEP, EXTRA = .235, .08                                # row pitch and extra space above the sum, inches


def panel(p, top, group, last, E):
    """Seven rows for one sample; returns the bottom of the panel."""
    H = 7 * STEP + EXTRA + .03; ax = {}
    for key, left, x in (("e", LE, XE), ("d", LD, XD)):
        a = ax[key] = p.axes(left, top, U * (x[1] - x[0]), H, xlim=x, ylim=(H, 0)); a.patch.set_alpha(0); a.set_yticks([]); a.spines["left"].set_visible(False)
        t = range(-6, 13, 3) if key == "e" else range(-6, 7, 3); a.set_xticks(t, [str(v).replace("-", "\u2212") for v in t] if last else []); a.tick_params(length=0, pad=4)
        a.spines["bottom"].set_visible(last); a.set_axisbelow(True); a.grid(axis="x", color=GREY, lw=.5); a.axvline(0, color=MUTED, lw=.9, zorder=1)
    for j, (t, label) in enumerate(ROWS):
        y = STEP * (j + .5) + (EXTRA if t == "sum0to3" else 0); r = E.loc[(group, t)]; strong = t in ("k=0", "sum0to3")
        if t == "k=0":
            p.block(M - .06, top + y - STEP / 2, W - 2 * M + .12, STEP, fc=PALE)
        if t == "sum0to3":
            p.rule(M, W - M, top + y - STEP / 2 - EXTRA / 2)
        p.text(M, top + y + .042, label, weight="bold" if strong else "normal")
        for s, kind in ((-.052, "reporting"), (.052, "calendar")):
            interval(ax["e"], y + s, r[f"b_{kind}"], r[f"low_{kind}"], r[f"high_{kind}"], kind)
        for s, kind in ((-.052, "difference"), (.052, "adjusted")):
            interval(ax["d"], y+s, r[f"b_{kind}"],r[f"low_{kind}"],r[f"high_{kind}"],kind)
    return top + H


def main():
    p = Page(5.05)
    E = data()
    p.text(LE, .15, "Growth response, WDI", size=HEAD, weight="bold")
    p.text(LD, .15, "Calendar minus reporting", size=HEAD, weight="bold")
    for x,y,kind,t in ((LE,.29,"reporting","Reporting-period match"), (LE,.47,"calendar","Calendar-year match"),
                       (LD,.29,"difference","Published WDI"), (LD,.47,"adjusted","Puerto Rico adjusted")):
        p.mark(x + .1, y, kind); p.text(x + .27, y + .035, t)
    top = .89
    for i, (g, name, what) in enumerate(BLOCKS):
        p.text(M, top - .075, name, size=HEAD, weight="bold"); p.text(M + text_width(name, HEAD, "bold") + .1, top - .075, what, color=MUTED)
        top = panel(p, top, g, last=i == 1, E=E) + .40
    p.save("fig_estimates")

if __name__ == "__main__":
    main()
