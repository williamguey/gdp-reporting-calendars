"""Verify reporting basis in the national tables, distinct from the UN AMA default.

The page numbers are one-based PDF pages, not printed pages (the five parts
number pages separately). The UN's 2025 National Accounts Statistics, Main
Aggregates and Detailed Tables, identifies the compiling institutions at the
start of each country chapter. Each table supplies its own reporting basis.
"""
import sys
import re
from pathlib import Path
import pandas as pd
import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW
from panelreg import DATA

# Table header pages in national submissions for economies in the default group.
HEADERS = dict(ABW=183, ATG=104, BHS=308, BLZ=453, BMU=482, BRB=361, COM=1085,
               CUW=1211, CYM=866, DMA=1359, FJI=1604, GRD=1843, GUM=1849,
               KNA=3826, MAC=1033, NCL=3197, PYF=1697, SXM=4034, TCA=4487,
               TLS=4386, TUV=4490, VCT=3842, VUT=4761)
# For the largest six, the constant-price table and the page containing GDP.
REAL = dict(ATG=("2.5",105), BMU=("1.2",482), FJI=("2.5",1605),
            KNA=("2.2",3827), MAC=("1.2",1034), VUT=("1.2",4761))


def main():
    d = pymupdf.open(RAW / "un_madt_2025/MADT2025.pdf")
    toc = [(p, n) for k,n,p in d.get_toc() if k == 4]
    rows, levels = [], []
    for iso, p in HEADERS.items():
        start, office = max((i,n) for i,n in toc if i <= p)
        assert 'Source' in d[start-1].get_text()
        s = d[p-1].get_text()
        table = REAL[iso][0] if iso in REAL else re.search(r"Table (\d+\.\d+)", s)[1]
        block = s.split("Table " + table + " ", 1)[1]
        assert "Western calendar year" in block[:270], (iso, block[:260])
        series = re.search(r"Series (\d+):", block)[1]
        rows.append(dict(iso3=iso, chapter=office, source_page=start, table_page=p,
                         table=table, series=series, basis="calendar"))
        if iso not in REAL:
            continue
        end = REAL[iso][1]
        for j in range(p+1, end+1):
            block += "\n" + d[j-1].get_text()
        assert "constant prices" in block[:105].lower() and "2014\n2015\n2016" in block
        values = block.split("Equals: GROSS DOMESTIC\nPRODUCT",1)[1].split()
        numbers = [float(t.rstrip("a")) for t in values[:12] if re.fullmatch(r"\d+\.\d+a?", t)]
        assert len(numbers) == (3 if iso == "KNA" else 11), (iso,numbers)
        for y, v in enumerate(numbers,2014):
            levels.append(dict(iso3=iso, year=y, gdp_constant_local_units=v, value_page=end))
    pd.DataFrame(rows).to_csv(DATA / "national_basis.csv",index=False)
    pd.DataFrame(levels).to_csv(DATA / "national_real.csv",index=False)


def island_rates():
    """Read national releases separately, retaining both vintages where they overlap."""
    rows = []
    for key, iso, idx, label, y0, y1 in [
        ('atg-2006','ATG',47,'Total',1977,2021),
        ('atg-2018','ATG',43,'GDP at market prices',2013,2025),
        ('kna-gdp','KNA',14,'Growth Rate %',2015,2024)
    ]:
        html = (RAW / key / "accounts.html").read_text(encoding="utf-8")
        entries = re.findall(r'(?is)<tr[^>]*>(.*?)</tr>',html)
        line = ' '.join(re.sub('(?s)<.*?>',' ',entries[idx]).split())
        assert line.startswith(label)
        vals = line[len(label):].strip().replace('- 15.3','-15.3').split()
        assert len(vals) == y1-y0+1
        for year,v in enumerate(vals,y0):
            if v!='-' and 1981 <= year <= 2019:
                rows.append(dict(iso3=iso,year=year,source=key,
                                 pct=float(v.replace('(','-').replace(')',''))))
    pd.DataFrame(rows).to_csv(DATA / "island_rates.csv",index=False)


def territories():
    """BEA methodology, page 20, and USVI Table 1.2, June 2024, page 7."""
    with pymupdf.open(RAW/"bea-methods/methods.pdf") as doc:
        assert "All fiscal year data sources are adjusted to a calendar year basis" in doc[19].get_text()
    with pymupdf.open(RAW/"bea-vir/vir.pdf") as doc:
        text = doc[6].get_text().replace("\u00a0"," ")
    heading, body = text.split("Gross domestic product",1)
    years = list(range(2012,2023))
    assert all(str(y) in heading for y in years)
    gdp = list(map(int,body.strip().replace(",","").splitlines()[:len(years)]))
    pd.DataFrame(dict(year=years,real_gdp_millions=gdp)).to_csv(
        DATA/"vir_bea.csv",index=False,lineterminator="\n")


if __name__ == "__main__":
    main()
    island_rates()
    territories()
