"""Acquire text layers of older World Bank statistical volumes with calendar notes."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import fetch  # noqa: E402

B = "https://documents1.worldbank.org/curated/en/"
JOBS = [
    ("wb_world_tables_1980", B + "461891468175765338/txt/multi0page.txt", "World Tables 1980"),
    ("wb_world_tables_1995", B + "281731468337205948/txt/multi0page.txt", "World Tables 1995"),
    ("wdi_print_1998", B + "745241468135933997/txt/multi0page.txt", "WDI 1998 printed edition"),
    ("wdi_print_1999", B + "705141468741325522/txt/multi0page.txt", "WDI 1999 printed edition"),
    ("wdi_print_2001", B + "988701468781815855/txt/World-development-indicators-2001.txt", "WDI 2001 printed edition"),
]


def go(j):
    folder, url, note = j
    errs = []
    for u in (url, url.replace("/txt/", "/text/"), url.replace("documents1.", "documents.").replace("/txt/", "/text/")):
        try:
            p = fetch(u, folder, "volume.txt", note=note, tries=2, timeout=60, quiet=True)
            return f"{folder}: {p.stat().st_size:,} bytes from {u}"
        except Exception as e:
            errs.append(str(e)[:120])
    return f"{folder}: FAILED {errs}"


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as ex:
        for m in ex.map(go, JOBS):
            print(m)
