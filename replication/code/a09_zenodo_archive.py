"""Selected members of the public archive of IMF WP 26/106 (Zenodo 20675989, CC-BY-4.0).

Members are read from the remote ZIP with range requests. The Stata code is read
for its definitions and never run. "daily gust pre tmpmax" fetches daily files.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rangezip import extract, list_members  # noqa: E402

URL = "https://zenodo.org/api/records/20675989/files/Replication_NRVZ_2026.zip/content"
P = "Replication_NRVZ_2026/"
SMALL = [P + "README.pdf", P + "Data/Others/rGDP.dta", P + "Data/Others/countryclassification.dta", P + "Data/Final/gadm0_year_extremeWeather_1940-2023.dta",
         P + "Data/Final/gadm0_year_extremeWeather_1940-2023_varlist.xlsx", P + "Data/Final/gadm0_weighted_climateVar_1940-2023_varlist.xlsx",
         P + "Data/WeightedClimateData/WeightedClimateData_Dashboard_Documentation.docx"]
SMALL += [P + f"Code/NRVZ_{n}.do" for n in ("01_cleanData", "2026_AppendixTableA1", "2026_Figure1", "2026_Figure4", "2026_Figure5", "2026_Figure6", "2026_HeterogeneousPanel", "2026_Table2", "2026_Table5")]
SMALL += [P + "Results/Table/" + n for n in ("Table5.rtf", "TableA1_AE.rtf", "TableA1_All.rtf", "TableA1_EMDE.rtf", "Table_2_Summary_statistics.xlsx", "xtdcce2_country_Nov11a.xlsx")]
DAILY = [P + f"Data/WeightedClimateData/_data_gadm0_era_{v}_pop_2015_daily.csv" for v in (sys.argv[2:] or ["gust", "pre", "tmpmax"])]


def main():
    h = list_members(URL); info = {i.filename: i for i in h[1].infolist()}
    for m in DAILY:
        print("daily member", m.split("/")[-1], "compressed MB", round(info[m].compress_size / 1e6, 1))
    jobs = DAILY if sys.argv[1:2] == ["daily"] else SMALL
    def one(m):
        n = m.split("/")[-1]
        try:
            extract(URL, m, "zenodo_20675989/" + n.replace(".", "_"), n, note="Zenodo 20675989, CC-BY-4.0", handle=h); return f"ok {n} {info[m].file_size}"
        except Exception as e:
            return f"FAIL {n}: {type(e).__name__} {e}"
    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(one, jobs):
            print(r)


if __name__ == "__main__":
    main()
