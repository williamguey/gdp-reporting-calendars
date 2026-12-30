"""Copy the calendar and exposure evidence tables into the package, and export the source manifest.

results/evidence/*.csv           : outputs of b01-b12 and c03 that support the concordance.
results/evidence/text_facts.json : the few numbers quoted in the text that rest on raw files only.
source_manifest.csv              : every downloaded file with URL, retrieval time, size and SHA-256.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a06_gdp_sources import pwt as pwt_files  # noqa: E402
from fetchlib import MANIFEST, RAW  # noqa: E402
from gdpio import unama, wdi  # noqa: E402
from panelreg import PKG, RES, read  # noqa: E402

FILES = ["calendar_documents", "quarterly_test", "quarter_label_check", "vintage_window_test", "vintage_shift_test", "source_window_test", "source_shift_test", "official_match", "pri_window_test", "nzl_window_test", "pak_window_test", "pri_label_test", "mus_release_test", "exposure_validation"]
# opened while looking for evidence, not used by any step
CONSULTED = {"pr_gao_ggd_97_101", "pr_gao_hrd_89_104fs", "pr_eclac_studies", "pr_eclac_appendix", "pr_cepal_2004", "pr_jp_apendice_2015", "pr_jp_informe_2010", "pr_cne_flmm", "wb_samoa_1987", "wb_tonga_1999", "wb_tonga_1999b", "wb_sources"}
TERMS = [("worldbank.org", "World Bank data and documents, CC BY 4.0 unless stated otherwise in the document"), ("ncei.noaa.gov", "NOAA, public domain in the United States"), ("zenodo.org", "CC BY 4.0"), ("dataverse.nl", "CC BY 4.0"),
         ("pik-potsdam.de", "TCE-DAT, CC BY 4.0"), ("gfz", "TCE-DAT, CC BY 4.0"), ("geonames.org", "CC BY 4.0"), ("unstats.un.org", "United Nations, terms of use of the UN Statistics Division"), ("api.imf.org", "International Monetary Fund, copyright and usage terms; attribution required"),
         ("gao.gov", "US Government work, public domain"), ("db.nomics.world", "DBnomics mirror; terms of the original provider (OECD, US Bureau of Labor Statistics)")]


def text_facts():
    D = RAW / "derived"; load = lambda n: json.loads((D / f"{n}.json").read_text(encoding="utf-8")); g = wdi("NY.GDP.MKTP.KD.ZG"); u = unama(); P = pd.read_pickle(D / "points.pkl"); one = lambda d: float(d[(d.iso3 == "PRI") & (d.year == 2004)].iloc[0, -1])
    return dict(wdi_last_updated=g.attrs["lastupdated"], pri_2004_wdi=one(g), pri_2004_un=float(100 * np.expm1(one(u) / 100)), geonames_economies_in_sample=len(set(P.iso3[P.kind == "geonames"]) & set(read("economies.csv").iso3)), **load("track_facts"), **load("conflict_facts"), **{f"tcedat_{k}": v for k, v in load("validation_counts").items()})


if __name__ == "__main__":
    out = RES / "evidence"; out.mkdir(exist_ok=True)
    for f in FILES:
        shutil.copyfile(RAW / "derived" / f"{f}.csv", out / f"{f}.csv")
    F = text_facts(); (out / "text_facts.json").write_text(json.dumps(F, indent=1), encoding="utf-8"); print(F)
    L = [json.loads(x) for x in MANIFEST.read_text(encoding="utf-8").splitlines() if x.strip()]; d = pd.DataFrame(L)
    d = d[~d.file.str.split("/").str[1].isin(CONSULTED)]; d = d[~d.file.str.contains("raw/lit_")]                                      # articles read for the literature review are cited, not redistributed
    d = d.drop_duplicates("file", keep="last").sort_values("file"); perm = {a[2]: a[0] for a in pwt_files()}
    d["url"] = [perm[Path(f).name] if "X-Amz-" in u else u for f, u in zip(d.file, d.url)]; assert not d.url.str.contains("X-Amz-").any()
    d["terms"] = [next((t for h, t in TERMS if h in u), "copyright of the publisher; cited, not redistributed") for u in d.url]
    miss = [f for f in d.file if not (RAW.parent / f).exists()]
    d[["file", "url", "retrieved_utc", "bytes", "sha256", "last_modified", "note", "terms"]].to_csv(PKG / "source_manifest.csv", index=False)
    print("evidence tables", len(FILES), "| manifest rows", len(d), "| listed files not on disk", len(miss), miss[:5]); print(d.terms.value_counts().to_string())
