"""Stress test using every stable documented WDI window irrespective of GDP fit.

Run after d05. These extra rows are a scenario, not validated GMD assignments.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from d05_published_inputs import cached, fiscal, period, name, back, mean_over, V
from panelreg import read, DATA


def scenario():
    iso, indices = cached()
    at = {c: i for i, c in enumerate(iso)}
    rows = []
    for r in read("published_panel.csv").itertuples():
        i, y = r.iso3, r.year
        if i in at and fiscal(i, y):
            a, b = period(i, y)
            values = {name(v, k): mean_over(indices[v], at[i], back(a, k), back(b, k))
                      for k in range(3) for v in V}
            rows.append(dict(iso3=i, year=y, **values))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    scenario().to_csv(DATA / "scenario.csv", index=False, float_format="%.9g", lineterminator="\n")
