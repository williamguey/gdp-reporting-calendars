"""Acquire storm sources.  Usage: python -I a02_storm_sources.py [tcedat|ibtracs|all]"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import fetch  # noqa: E402

T = "https://datapub.gfz-potsdam.de/download/10.5880.PIK.2017.005/"
I = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-"
     "stewardship-ibtracs/v04r01/access/csv/")
JOBS = {
    "tcedat": [
        (T + "TCE-DAT_historic-exposure_1950-2015.csv", "tcedat_historic", "TCE-DAT_historic-exposure_1950-2015.csv", "TCE-DAT historic exposure"),
        (T + "TCE-DAT_2015-exposure_1950-2015.csv", "tcedat_fixed2015", "TCE-DAT_2015-exposure_1950-2015.csv", "TCE-DAT exposure at 2015 patterns"),
        (T + "Data-description_TCE-DAT_2017.005.pdf", "tcedat_description_005", "description.pdf", "TCE-DAT description"),
    ],
    "ibtracs": [
        (I + "ibtracs.ALL.list.v04r01.csv", "ibtracs_all_v04r01", "ibtracs.ALL.list.v04r01.csv", "IBTrACS v04r01 all storms"),
    ],
}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs = [j for k, v in JOBS.items() if which in (k, "all") for j in v]
    with ThreadPoolExecutor(4) as ex:
        for p in ex.map(lambda j: fetch(j[0], j[1], j[2], note=j[3], timeout=300), jobs):
            print(p.name, p.stat().st_size)
