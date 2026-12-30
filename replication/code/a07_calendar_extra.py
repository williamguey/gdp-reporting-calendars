"""Extra calendar evidence: Pacific island report (1993), Puerto Rico payroll jobs (BLS),
Pacific Data Hub dataflow list."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import fetch  # noqa: E402

D = "https://documents1.worldbank.org/curated/en/"
JOBS = [(D + "490051468028865905/txt/multi0page.txt", "wb_pacific_1993", "volume.txt", "Pacific Island Economies 1993"),
        ("https://stats-sdmx-disseminate.pacificdata.org/rest/dataflow/SPC/all/latest?detail=allstubs", "spc_dataflows", "flows.xml", "SPC dataflows")]
JOBS += [("https://api.db.nomics.world/v22/series/BLS/sm/SMS72000000000000001?observations=1", "bls_pr_payroll_dbn", "SMS72000000000000001.json",
          "BLS CES total nonfarm payroll, Puerto Rico, seasonally adjusted (DBnomics mirror)")]


def go(j):
    try:
        p = fetch(*j[:3], note=j[3], tries=2, timeout=60, quiet=True)
        return f"{j[1]} {p.stat().st_size:,}"
    except Exception as e:
        return f"FAILED {j[1]} {str(e)[:140]}"


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as ex:
        for m in ex.map(go, JOBS):
            print(m)
