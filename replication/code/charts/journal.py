"""Journal figure defaults. Latin Modern text and neutral greys for vector output."""
from pathlib import Path
import tempfile, os, shutil, subprocess
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)
MAN = ROOT.parent / "manuscript"
INK, DARK, MID, MUTED, GREY, PALE, SHADE = "0.04", "0.10", "0.28", "0.26", "0.76", "0.92", "0.84"
TEMP = tempfile.TemporaryDirectory()

def roman():
    """Use Latin Modern Roman from TeX. Convert cubic outlines to quadratic curves
    in memory for Matplotlib's TrueType PDF writer. No system font is modified."""
    paths = []
    if os.environ.get("LM_FONTS"):
        paths.append(Path(os.environ["LM_FONTS"]))
    if shutil.which("kpsewhich"):
        found = subprocess.run(["kpsewhich", "lmroman10-regular.otf"], capture_output=True, text=True).stdout.strip()
        if found:
            paths.append(Path(found).parent)
    paths += list((Path.home() / "Library/Caches/TectonicProject.Tectonic/bundles/data").glob("*/"))
    paths += [Path("/usr/share/texmf/fonts/opentype/public/lm"), Path("/usr/share/fonts/opentype/lmodern")]
    folder = next((d for d in paths if all((d/f"lmroman10-{s}.otf").is_file() for s in ("regular","bold","italic"))), None)
    if folder is None:
        print("Latin Modern Roman unavailable. Using the bundled STIX Roman. See README for exact typography.")
        return "STIXGeneral"
    from fontTools.ttLib import TTFont
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools import subset
    for face,style in (("regular","Regular"),("bold","Bold"),("italic","Italic")):
        otf = TTFont(folder / f"lmroman10-{face}.otf",recalcTimestamp=False)
        sub = subset.Subsetter()
        sub.populate(unicodes=[u for u in otf.getBestCmap() if u < 0x300 or u in range(0x370,0x400) or 0x2000 <= u <= 0x2300])
        sub.subset(otf)
        src = otf.getGlyphSet()
        fb=FontBuilder(otf['head'].unitsPerEm, isTTF=True)
        fb.setupGlyphOrder(otf.getGlyphOrder())
        fb.setupCharacterMap(otf.getBestCmap())
        glyphs={}
        for name in otf.getGlyphOrder():
            pen=TTGlyphPen(None)
            src[name].draw(Cu2QuPen(pen,0.55,reverse_direction=True))
            glyphs[name]=pen.glyph()
        fb.setupGlyf(glyphs)
        fb.setupHorizontalMetrics(otf["hmtx"].metrics)
        for tag in ["hhea","OS/2","name"]:
            fb.font[tag]=otf[tag]
        fb.font["head"].macStyle=otf["head"].macStyle
        fb.font["head"].created=fb.font["head"].modified=otf["head"].created
        fb.font.recalcTimestamp=False
        fb.setupPost(italicAngle=otf["post"].italicAngle)
        path=Path(TEMP.name)/f"lmroman10-{face}.ttf"
        fb.save(path)
        fm.fontManager.addfont(path)
        # Explicit family selection also avoids duplicate, locally installed OTF faces.
        from dataclasses import replace
        fm.fontManager.ttflist[-1]=replace(fm.fontManager.ttflist[-1],name="Paper Roman")
    return "Paper Roman"

FONT=roman()
mpl.rcParams.update({"axes.prop_cycle":mpl.cycler(color=[INK]),"font.family":FONT,"font.size":9.3,"pdf.fonttype":42,"ps.fonttype":42,
    "axes.edgecolor":MUTED,"text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.55,"axes.titlesize":10,
    "axes.titlelocation":"left","legend.frameon":False,"legend.fontsize":9,"hatch.linewidth":.45,
    "xtick.major.width":.55,"ytick.major.width":.55,"xtick.major.size":2.5,"ytick.major.size":2.5,
    "figure.facecolor":"white","savefig.facecolor":"white","text.hinting":"none","mathtext.fontset":"cm"})
def save(fig,name):
    dst=OUT/(name+".pdf")
    from matplotlib.transforms import Bbox
    box="tight"
    if name in ("fig_days","fig_moved"):
        fig.canvas.draw()
        box=fig.get_tightbbox(fig.canvas.get_renderer())
        clip=.84 if name=="fig_days" else 0
        box=Bbox.from_extents(.28,box.y0+clip-.025,6.99,box.y1-clip+.025)
    fig.savefig(dst,bbox_inches=box,pad_inches=.04,metadata={"CreationDate":None,"Creator":None,"Producer":None})
    plt.close(fig)
    if MAN.is_dir():
        (MAN / "figures").mkdir(exist_ok=True)
        shutil.copyfile(dst,MAN/"figures"/dst.name)
    print(name,flush=True)
