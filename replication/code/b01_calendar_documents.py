"""Parse fiscal-year entries from printed WDI editions and current WDI metadata.

Output raw/derived/calendar_documents.csv: one row per document and economy with
fiscal year end and national accounts reporting basis (CY/FY) as printed.
In the scanned volumes of 1998, 1999 and 2002, "FV", "'Iy" and "trY" are misread "FY" and "3 1" is "31";
each occurrence was checked against the printed line.
"""
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW  # noqa: E402

MON = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
ROW = re.compile(rf"(?P<date>(?:{MON})[a-z]*\.?,?\s*(?:3 1|\d{{1,2}}))\s*[,.]?\s*(?P<basis>CY|FY|Cy|Fy|FV|'Iy|trY)\b")
NAMES = {  # printed name fragments -> ISO3 for economies that matter here
    "Afghanistan": "AFG", "Australia": "AUS", "Bangladesh": "BGD", "Botswana": "BWA", "Cameroon": "CMR",
    "Canada": "CAN", "Egypt": "EGY", "Ethiopia": "ETH", "Gambia": "GMB", "Haiti": "HTI", "India": "IND",
    "Indonesia": "IDN", "Iran": "IRN", "Japan": "JPN", "Kenya": "KEN", "Kuwait": "KWT", "Lesotho": "LSO",
    "Malawi": "MWI", "Mauritius": "MUS", "Myanmar": "MMR", "Namibia": "NAM", "Nepal": "NPL",
    "New Zealand": "NZL", "Nigeria": "NGA", "Pakistan": "PAK", "Puerto Rico": "PRI", "Sierra Leone": "SLE",
    "Singapore": "SGP", "South Africa": "ZAF", "Swaziland": "SWZ", "Eswatini": "SWZ", "Sweden": "SWE", "Thailand": "THA",
    "Uganda": "UGA", "United States": "USA", "Zimbabwe": "ZWE", "Samoa": "WSM", "Tonga": "TON", "Marshall": "MHL",
    "Micronesia": "FSM", "Palau": "PLW", "Zambia": "ZMB", "Tanzania": "TZA", "Sudan": "SDN", "South Sudan": "SSD", "American Samoa": "ASM", "Jamaica": "JAM",
    "Trinidad": "TTO", "Bhutan": "BTN", "Sri Lanka": "LKA", "Hong Kong": "HKG", "Ghana": "GHA", "Rwanda": "RWA",
    "Burundi": "BDI", "Yemen": "YEM", "Papua": "PNG", "Dominican": "DOM", "Philippines": "PHL",
}


def norm_date(s):
    m = re.match(rf"({MON})[a-z]*\.?,?\s*(\d{{1,2}})", s.replace("3 1", "31"))
    return f"{['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'].index(m.group(1)) + 1:02d}-{int(m.group(2)):02d}"


def parse(y):
    d = RAW / f"wdi_print_{y}"
    f = next(d.iterdir())
    rows = []
    if f.suffix == ".txt":
        lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
    else:
        import pymupdf
        doc = pymupdf.open(f)
        lines = []
        for p in doc:
            t = p.get_text("words")
            if sum(w[4] in ("CY", "FY") for w in t) < 4:
                continue
            # rebuild visual rows, splitting columns wider apart than 12 pt
            t.sort(key=lambda w: (round(w[3] / 3), w[0]))
            cur, last = [], None
            for w in t:
                k = round(w[3] / 3)
                if last is not None and k != last:
                    lines.append("  ".join(cur)); cur = []
                cur.append(w[4]); last = k
            lines.append("  ".join(cur))
    for ln in lines:
        prev = 0
        for m in ROW.finditer(ln):
            left = re.sub(r"\s+", " ", ln[prev:m.start()])
            prev = m.end()
            hits = [(left.rfind(k) + len(k), len(k), k) for k in NAMES if k in left]     # the last name on the row, in its longest form
            name = max(hits)[2] if hits else None
            rows.append(dict(document=f"WDI {y}", year=y, iso3=NAMES.get(name), printed=left.strip()[-60:],
                             fye=norm_date(m.group("date")), basis="CY" if m.group("basis").upper() == "CY" else "FY"))
    return y, rows


def current():
    c = pd.read_csv(RAW / "wdi_current_country/WDICountry.csv", encoding="utf-8-sig")
    out = []
    for _, r in c.iterrows():
        n = str(r["Special Notes"])
        m = re.search(r"[Ff]iscal year[- ]end(?:s on)?:?\s*([A-Z][a-z]+ \d{1,2})", n)
        if not m:
            continue
        fy = bool(re.search(r"it is fiscal year-based|national accounts data: FY", n))
        out.append(dict(document="WDI Dec 2026 metadata", year=2026, iso3=r["Country Code"], printed=n[:400],
                        fye=norm_date(m.group(1)), basis="FY" if fy else "CY"))
    return out


if __name__ == "__main__":
    ys = [y for y in range(1998, 2018) if (RAW / f"wdi_print_{y}").exists()]
    with ProcessPoolExecutor(6) as ex:
        res = dict(ex.map(parse, ys))
    allr = [r for y in ys for r in res[y]] + current()
    d = pd.DataFrame(allr)
    (RAW / "derived").mkdir(exist_ok=True)
    d.to_csv(RAW / "derived" / "calendar_documents.csv", index=False)
    print("rows by document"); print(d.groupby("document").size().to_string())
    print("unmatched non-December rows:")
    print(d[d.iso3.isna() & (d.fye != "12-31")][["document", "printed", "fye", "basis"]].drop_duplicates("printed").to_string())
    k = d[d.iso3.notna() & ((d.fye != "12-31") | (d.basis == "FY"))].copy()
    k["v"] = k.fye + k.basis.str[0]
    keep = k.iso3.unique()
    k = d[d.iso3.isin(keep)].copy(); k["v"] = k.fye + k.basis.str[0]
    print(k.pivot_table(index="iso3", columns="year", values="v", aggfunc=lambda s: "/".join(sorted(set(s)))).fillna(".").to_string())
