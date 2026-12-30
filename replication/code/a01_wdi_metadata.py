"""Acquire WDI country metadata: current bulk file and 2005-2010 archive vintages.

Small members are read from the remote ZIP files with range requests.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rangezip import extract, list_members  # noqa: E402

B = "https://databank.worldbank.org/data/download/"
CUR = B + "WDI_CSV.zip"
jobs = [(CUR, "WDICountry.csv", "wdi_current_country", "WDICountry.csv"),
        (CUR, "WDIcountry-series.csv", "wdi_current_country_series", "WDIcountry-series.csv"),
        (CUR, "WDISeries.csv", "wdi_current_series", "WDISeries.csv")]
for v in ["2005_04", "2005_09", "2006_04", "2006_09", "2007_04", "2007_09", "2008_04",
          "2008_09", "2008_12", "2009_05", "2009_10", "2010_04"]:
    jobs.append((B + f"archive/WDI_{v}.zip", None, f"wdi_arch_country_{v}", None))


def run(j):
    url, member, folder, name = j
    try:
        h = list_members(url)
        if member is None:
            c = [i.filename for i in h[1].infolist()
                 if "country" in i.filename.lower() and i.filename.lower().endswith((".xls", ".xlsx", ".csv"))]
            if not c:
                return f"NO COUNTRY FILE {url}: {[i.filename for i in h[1].infolist()]}"
            member = c[0]
            name = "WDIcountry" + Path(member).suffix.lower()
        extract(url, member, folder, name, note="WDI country metadata", handle=h)
        return f"done {folder}"
    except Exception as e:
        return f"FAIL {url}: {e}"


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as ex:
        for m in ex.map(run, jobs):
            print(m)
