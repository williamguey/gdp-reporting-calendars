"""Run the analysis in order. Usage: python -I run_all.py [first_stage] [last_stage]

Stage 0  acquisition (network, about 1.5 GB into raw/ next to this folder)
Stage 1  calendars: documents, quarterly and vintage tests, concordance   (needs raw/)
Stage 2  storm exposure                                                   (needs raw/)
Stage 3  compact inputs in data/                                          (needs raw/)
Stage 4  incidence and transfer matrices, no GDP response used            (data/ only)
Stage 5  estimates                                                        (data/ only)
Stage 6  figures, tables and number checks                                (data/ and results/ only)

`python -I run_all.py 4 6` reproduces every estimate, figure and table offline.
Independent steps in a stage run side by side, three at a time. The output of each step
goes to results/logs/.
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PKG = Path(__file__).resolve().parent; CODE = PKG / "code"; LOG = PKG / "results" / "logs"
STAGES = [
    [["a01_wdi_metadata"], ["a02_storm_sources"], ["a03_wdi_print_editions"], ["a04_tcedat_grid"], ["a05_wb_older_volumes"], ["a06_gdp_sources"], ["a07_calendar_extra"], ["a08_official_documents"], ["a09_zenodo_archive"], None, ["a09_zenodo_archive", "daily", "gust", "pre", "tmpmax"]],
    [["b01_calendar_documents"], ["b02_quarterly_test"], None, ["b03_quarter_label_check"], ["b04_vintage_test"], ["b05_source_labels"], ["b06_puerto_rico_window"], ["b07_official_match"], ["b09_new_zealand"], ["b10_label_by_database"], ["b12_conflicting_documents"], None, ["b08_concordance"]],
    [["c01_prepare_tracks"], None, ["c02_wind_exposure"], None, ["c03_validate_exposure"], None, ["b11_collect_evidence"]],
    [["d01_panel"], None, ["d04_quarterly_inputs"], ["d05_published_inputs"], None, ["d06_weather_check"], ["d07_scenario"], ["d08_tonga"], ["d09_national"], ["d10_tce"], ["d11_fiscal"]],
    [["d02_incidence"], ["d03_subsamples"]],
    [["e01_main", "P64"], ["e01_main", "D"], ["e01_main", "P34"], ["e02_randomization", "P64"], ["e02_randomization", "D"], ["e02_randomization", "P34"], ["e03_alignment_tests"], ["e04_sensitivity", "P64"], ["e04_sensitivity", "D"], ["e04_sensitivity", "P34"],
     ["e04_sensitivity", "P96"], ["e05_quarterly"], ["e06_published"], ["e08_quarterly_robust"], ["e09_encompassing_rotation", "P64"], ["e09_encompassing_rotation", "D"], ["e09_encompassing_rotation", "P34"], None, ["e10_weather"], None, ["e11_weather_exhibits"], ["e12_influence"], ["e13_coverage"], ["e14_pulse"], ["e15_scenario"], None, ["e16_calendar_checks"], ["e17_national"], None, ["e18_jackknife"], ["e19_exposure"], ["e20_benchmarks"]],
    [["f01_figures"], ["f02_tables"], None, ["g01_checks"]],
]


def step(c):
    t = time.time(); r = subprocess.run([sys.executable, "-I", "-B", str(CODE / (c[0] + ".py")), *c[1:]], cwd=PKG, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (LOG / ("_".join(c) + ".txt")).write_text(r.stdout + ("\n[stderr]\n" + r.stderr if r.returncode else ""), encoding="utf-8")
    print(f"{'ok  ' if r.returncode == 0 else 'FAIL'} {' '.join(c):42s} {time.time() - t:5.0f} s", flush=True); return r.returncode


if __name__ == "__main__":
    LOG.mkdir(parents=True, exist_ok=True); a = int(sys.argv[1]) if len(sys.argv) > 1 else 0; b = int(sys.argv[2]) if len(sys.argv) > 2 else len(STAGES) - 1; bad = 0
    for s in range(a, b + 1):
        group = []
        for c in STAGES[s] + [None]:                       # None is a barrier: earlier steps must finish first
            if c is not None:
                group.append(c); continue
            with ThreadPoolExecutor(3) as ex:
                bad += sum(x != 0 for x in ex.map(step, group))
            group = []
            if bad:
                sys.exit(f"stopped: {bad} step(s) failed, see {LOG}")
    print("all steps finished")
