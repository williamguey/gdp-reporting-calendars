"""Figure 4. Where a calendar-year match records a hypothetical effect."""
from common import *  # noqa: F403

import panelreg as pr
import numpy as np

def weights():
    # Upper block uses the original pooled and split regressions.
    q = pd.DataFrame(index=list(pr.KS))
    q["reporting_match"] = (q.index == 0).astype(float)
    for group in ("pooled", "fiscal"):
        q["calendar_"+group] = table(f"transfer_{group}_P64.csv").true_0.to_numpy()
    # Lower block uses the fiscal subsample alone, as in d03_subsamples.
    A,O=pr.load()
    panel=pr.sample(O)
    d=panel[panel.fy].reset_index(drop=True)
    C,R,_,Z=pr.blocks(A,d,"P64")
    Q=pr.basis(d)
    t=table("transfer_subsamples.csv")
    t=t[(t["index"]=="P64") & (t["sample"]=="Fiscal reporters only")].iloc[0]
    for key,x,col in [("reporting",R,"true"), ("calendar",C,"cal")]:
        v=np.linalg.lstsq(pr.proj(x,Q),pr.proj(-Z,Q),rcond=1e-10)[0].ravel()
        q["loss_"+key+"_fiscal_only"]=v
        np.testing.assert_allclose(v[2:5],[t[f"loss_{col}{j}"] for j in range(3)],atol=1e-9)
    return q
T=weights()
K=list(T.index)
HEADS = [("2 years", "before"), ("1 year", "before"), ("Storm\u2019s", "year"), ("1 year", "after"), ("2 years", "after"), ("3 years", "after")]
X0, CW = 1.74, .89                                      # left edge of the first year column and column width, inches


def main():
    p = Page(5.85)
    p.block(X0 + 2 * CW, .78, CW, 4.45, fc=PALE)
    for i, h in enumerate(HEADS):
        for j, t in enumerate(h):
            p.text(X0 + CW * (i + .5), .97 + .15 * j, t, ha="center", weight="bold" if i == 2 else "normal", color=INK if i == 2 else MUTED)

    # upper block: an effect of 100 confined to the storm's own reporting year
    p.text(M, .97, "(a) One-year effect", size=HEAD, weight="bold"); p.text(M, 1.12, "100 in the storm\u2019s year", color=MUTED)
    rows = [("Reporting-period", "assumed response", "reporting_match", "reporting"), ("Calendar-year", "all 92 economies", "calendar_pooled", "calendar"), ("Calendar-year", "fiscal years, split model", "calendar_fiscal", "calendar")]
    pitch, top, unit, low = .885, 1.24, .60, 10          # row pitch, top of the first row, height of 100 (inches) and room below zero (same scale)
    for r, (name, who, col, kind) in enumerate(rows):
        y = top + pitch * r; ax = p.axes(X0, y, CW * 6, pitch); ax.set(xlim=(-.5, 5.5), ylim=(-low, 100 * pitch / unit - low)); ax.axis("off")
        ax.plot([-.5, 5.5], [0, 0], color=MUTED, lw=.8, zorder=4)
        if kind == "calendar":                           # outline of the whole effect in the year where it belongs
            ax.add_patch(Rectangle((2 - .29, 0), .58, 100, fill=False, ec=DARK, lw=1, ls=(0, (3, 2)), zorder=2))
        for i, v in enumerate(100 * T[col]):
            if kind == "calendar" or v:
                bar(ax, i, v, .58, kind)
            big = abs(v) > 5; at = 100 if (i == 2 and v > 60) else max(v, 0)
            ax.text(i, at + 4, signed(v, 0 if v in (0, 100) else 1, plus=False), ha="center", va="bottom", fontsize=9.5 if big else BODY, weight="bold" if big else "normal", color=INK if big else MUTED, zorder=6)
        if r == 2:
            ax.annotate("", (2.69, 62), (2.0, 62), arrowprops=dict(arrowstyle="-|>,head_length=.45,head_width=.22", color=MID, lw=1.0, shrinkA=0, shrinkB=0), zorder=7)
        base = y + pitch - low * unit / 100; c = DARK if kind == "reporting" else MID
        p.text(M, base - .335, name, weight="bold", color=c); p.text(M, base - .185, "match", weight="bold", color=c); p.text(M, base - .02, who, color=MUTED)

    # lower block: the growth path of a loss that never fades, fiscal reporters alone
    zero, scale = 4.36, .82                              # position of zero and height of one percentage point, inches
    p.rule(M, W - M, zero - .235)
    ax = p.axes(X0, zero - .1, CW * 6, 1.0); ax.set(xlim=(-.5, 5.5), ylim=(-.9 / scale, .1 / scale)); ax.axis("off"); ax.plot([-.5, 5.5], [0, 0], color=MUTED, lw=.8, zorder=4)
    for i, k in enumerate(K):
        for s, col, kind in ((-.225, "loss_reporting_fiscal_only", "reporting"), (.225, "loss_calendar_fiscal_only", "calendar")):
            v = T.loc[k, col]; bar(ax, i + s, v, .27, kind); big = abs(v) > .05
            ax.text(i + s, min(v, 0) - .045, signed(v, 2, plus=False), ha="center", va="top", fontsize=BODY if big else NOTE, weight="bold" if big else "normal", color=INK if big else MUTED, zorder=6)
    p.text(M, zero + .06, "(b) Permanent loss", size=HEAD, weight="bold")
    for j, t in enumerate(("output stays 1% lower", "fiscal subsample")):
        p.text(M, zero + .21 + .15 * j, t, color=MUTED)
    p.text(X0 + .06, zero + .56, "Change in annual growth,", color=MUTED); p.text(X0 + .06, zero + .71, "percentage points", color=MUTED)
    x = X0 + 4.02 * CW
    for j, (kind, t) in enumerate((("reporting", "Reporting-period match"), ("calendar", "Calendar-year match"))):
        y = zero + .56 + .19 * j; s = dict(fc=DARK, ec=DARK) if kind == "reporting" else dict(fc=SHADE, ec=MID, hatch="//////")
        p.block(x, y - .095, .15, .105, zorder=3, **{**s, "lw": 1}); p.text(x + .22, y, t)
    p.save("fig_transfer")


if __name__ == "__main__":
    main()
