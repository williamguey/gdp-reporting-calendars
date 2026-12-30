"""Acquire annual and quarterly GDP series.

Usage: python -I a06_gdp_sources.py [wdi|qnea|vintages|weo|unama|pwt ...]   (default: all)
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import fetch  # noqa: E402

WB = "https://api.worldbank.org/v2/"
IMF = "https://api.imf.org/external/sdmx/2.1/"
VINT = ("AFG AUS BGD BWA CMR EGY ETH FSM GMB HTI IND IRN JPN KEN LSO MHL MMR MUS NAM NPL NRU NZL PAK PLW PRI "
        "SDN SGP SSD SWZ THA TON TZA UGA WSM ZAF PHL JAM DOM FJI VUT").split()


def wdi():
    ind = ["NY.GDP.MKTP.KN", "NY.GDP.MKTP.KD.ZG", "NY.GDP.MKTP.KD", "SP.POP.TOTL"]
    return [(f"{WB}country/all/indicator/{i}?format=json&per_page=30000", f"wdi_api_{i}", f"{i}.json", f"WDI {i}") for i in ind]


def qnea():
    return [(f"{IMF}data/IMF.STA,QNEA/.B1GQ.Q...Q?startPeriod=1950-Q1", "imf_qnea", "qnea_b1gq_volume.xml",
             "IMF QNEA GDP volumes, quarterly"),
            (f"{IMF}data/IMF.STA,ANEA/.B1GQ.Q...A?startPeriod=1950", "imf_anea", "anea_b1gq_volume.xml",
             "IMF ANEA GDP volumes, annual")]


def vintages():
    return [(f"{WB}sources/57/country/{c}/series/NY.GDP.MKTP.KN/version/all/time/all?format=json&per_page=20000",
             f"wdi_vintages/{c}", f"{c}_NY.GDP.MKTP.KN.json", f"WDI archive vintages {c}") for c in VINT]


def weo():
    return [(f"{IMF}data/IMF.RES,WEO/.NGDP_RPCH.A?startPeriod=1980", "imf_weo", "weo_ngdp_rpch.xml", "IMF WEO real GDP growth"),
            (f"{IMF}data/IMF.RES,WEO/.NGDP_R.A?startPeriod=1980", "imf_weo_level", "weo_ngdp_r.xml", "IMF WEO real GDP")]


def unama():
    return [("https://unstats.un.org/unsd/amaapi/api/file/3", "un_ama_file3", "file3.xlsx", "UN AMA download file 3"),
            ("https://unstats.un.org/unsd/amaapi/api/file/1", "un_ama_file1", "file1.xlsx", "UN AMA download file 1"),
            ("https://unstats.un.org/unsd/amaapi/api/file/6", "un_ama_file6", "file6.xlsx", "UN AMA download file 6")]


def pwt():
    return [("https://dataverse.nl/api/access/datafile/554105", "pwt110", "pwt110.xlsx", "Penn World Table 11.0, doi:10.34894/FABVLR, CC BY 4.0"),
            ("https://dataverse.nl/api/access/datafile/554031", "pwt110_whatsnew", "pwt110_whatsnew.pdf", "What is new in PWT 11.0")]


if __name__ == "__main__":
    jobs = [j for a in (sys.argv[1:] or ["wdi", "qnea", "vintages", "weo", "unama", "pwt"]) for j in globals()[a]()]

    def go(j):
        try:
            p = fetch(j[0], j[1], j[2], note=j[3], tries=3, timeout=90, quiet=True)
            return f"{j[1]}/{j[2]} {p.stat().st_size:,}"
        except Exception as e:
            return f"FAILED {j[1]}: {str(e)[:180]}"
    with ThreadPoolExecutor(8) as ex:
        for m in ex.map(go, jobs):
            print(m)
