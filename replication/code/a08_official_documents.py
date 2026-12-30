"""Acquire the official publications behind the calendar: accounts by named fiscal year, and statements of the reporting year."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import fetch  # noqa: E402

WB = "https://documents1.worldbank.org/curated/en/"
PR = "https://docs.pr.gov/files/JP-Junta%20de%20Planificacion/Programa%20de%20Planificaci%C3%B3n%20Econ%C3%B3mica%20y%20Social/"
P = "https://pitiviti.org/storage/dm/"
DOCS = {
    "pr_jp_proyecciones_2020_2030": PR + "Proyecciones%20Econ%C3%B3micas/Proyecciones%20Econ%C3%B3micas%20a%20Largo%20Plazo/Proyecciones-Economicas-a-Largo-Plazo-2020-2030.pdf",
    "fsm_review_fy2018": P + "2021/08/fsm-fy18-econreview-web-remediated-20210825003517151.pdf",
    "plw_review_fy2018": P + "2021/05/palau-fy18-econreview-web-remediated-20210529220553160.pdf",
    "rmi_review_2024": P + "2024/04/rmi-econreview-2024-digital-final-20240417023809181.pdf",
    "hti_ihsi_2021": "https://ihsi.gouv.ht/public/documents/COMPTESNATIONAUX_BASE2012_SERIEREVISEE_03072021.pdf",
    "hti_ihsi_2024": "https://ihsi.gouv.ht/public/storage/ce-datas/July2024/7JxpXrSHSg91eHL61wsj.pdf",
    "mmr_mem_june2024": "https://thedocs.worldbank.org/en/doc/4a3168f50b0e4e216993c9aa6ab3fe25-0070012024/original/MEM-JUNE-2024-Livelihoods-under-Threat.pdf",
    "ton_rbt_ar2019": "https://www.reservebank.to/data/docs/publications/ar/annual_report_2019_eng.pdf",
    "wb_sasia_focus_2021": WB + "933841617257436532/pdf/South-Asia-Economic-Focus-Spring-2021-South-Asia-Vaccinates.pdf",
    "pr_gao_18_387": "https://www.gao.gov/assets/700/691944.pdf",                 # real growth by fiscal year 1991-2016, p. 61
    "pr_gao_06_541": "https://www.gao.gov/assets/gao-06-541.pdf",                 # accounts follow the 1 July-30 June fiscal year, p. 33
    "mus_na_digest_2010": "https://statsmauritius.govmu.org/Documents/Statistics/Digests/National_Accounts/Digest_NA_Yr10.pdf",      # calendar-year accounts, p. 12
}
OTHER = {  # not PDF: (address, file name)
    "ton_statistics_2025": ("https://tongastats.gov.to/download/509/2024-25/13223/gdp-table-2024-25.xlsx", "gdp.xlsx"),
    "un_madt_2025": ("https://unsdsna.azure-api.net/files/publications/MADT2025.pdf", "MADT2025.pdf"),
    "atg-2006": ("https://statistics.gov.ag/subjects/economic-accounts/gross-domestic-product-growth-rate-by-economic-activity-in-constant-2006-prices-1977-2021p/", "accounts.html"),
    "atg-2018": ("https://statistics.gov.ag/subjects/economic-accounts/economic-accounts_gross-domestic-product-growth-rate-by-economic-activity-in-constant-2018-prices-2012-2024/", "accounts.html"),
    "kna-gdp": ("https://www.stats.gov.kn/topics/economic-statistics/national-accounts-balance-of-payments/st-kitts-and-nevis-gross-domestic-product-gdp-summary-2015-2024/", "accounts.html"),
    "bea-methods": ("https://www.bea.gov/sites/default/files/methodologies/summary-of-methods-gdp-american-samoa-cnmi-guam-usvi.pdf", "methods.pdf"),
    "bea-vir": ("https://www.bea.gov/sites/default/files/2024-06/vigdp0624.pdf", "vir.pdf"),
    "bbs-long": ("https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2024/12/f9eeb40740ac4539bec60943d3124626.pdf", "bbs.pdf"),
    "ton-budget": ("https://finance.gov.to/sites/default/files/2020-09/Budget%20Statement%202003-2004.pdf", "budget.pdf"),
    "wsm-june": ("https://www.sbs.gov.ws/images/sbs-documents/Finance/GDP/2021/GDP_Report-June_2021_quarter.xlsx", "growth.xlsx"),
    "sju-irma": ("https://www.weather.gov/sju/irma2017", "report.html"),
    "wsm-dec": ("https://www.sbs.gov.ws/images/sbs-documents/Finance/GDP/2021/dec/GDP-P_TABLES_Dec_2021_Quarter.xlsx", "tables.xlsx"),
    "un_fiscal_notes": ("https://unstats.un.org/unsd/snaama/Metadata/Notes", "notes.html"),
    "pr_eclac_2004": ("https://repositorio.cepal.org/server/api/core/bitstreams/d6666e8e-c3e0-450c-b0c5-57c811ce9e3b/content", "text.txt"),    # LC/MEX/L.646, https://hdl.handle.net/11362/37901
    "wdi_pri_nominal": ("https://api.worldbank.org/v2/country/PRI/indicator/NY.GDP.MKTP.CD?format=json&per_page=200", "PRI_NY.GDP.MKTP.CD.json"),
    "wb_helpdesk_201203": ("https://datahelpdesk.worldbank.org/knowledgebase/articles/201203-are-all-wdi-series-on-a-calendar-year-reporting-pe", "page.html"),
    "wb_samoa_1996": (WB + "794141468306861619/txt/multi-page.txt", "volume.txt"), "wb_tonga_1989": (WB + "471811468308673707/txt/multi-page.txt", "volume.txt"),
}


def go(k):
    u, n = OTHER.get(k) or (DOCS[k], "doc.pdf")
    try:
        p = fetch(u, k, n, note="official evidence on reporting years", tries=2, timeout=60, quiet=True)
        return f"{k} {p.stat().st_size:,}"
    except Exception as e:
        return f"FAILED {k} {str(e)[:150]}"


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as ex:
        for m in ex.map(go, [*DOCS, *OTHER]):
            print(m)
