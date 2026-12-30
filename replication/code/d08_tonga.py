"""Extract GDP at purchase prices for July–June years in Tonga's 2024/25 release."""
import sys
from pathlib import Path

import openpyxl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetchlib import RAW
from panelreg import DATA

if __name__ == "__main__":
    book = openpyxl.load_workbook(RAW / "ton_statistics_2025/gdp.xlsx", read_only=True, data_only=True)
    sheet = book["Table 3"]
    assert "constant 2016-17 prices" in sheet["A1"].value
    assert sheet["A41"].value == "GDP at purchase prices"
    rows = []
    for col in range(2, 13):
        fy = sheet.cell(2, col).value.strip()
        end = int(fy[:4]) + 1
        assert fy[5:7] == str(end)[-2:]
        rows.append(dict(period=fy, end_year=end, gdp_2016_17_thousand=sheet.cell(41, col).value))
    pd.DataFrame(rows).to_csv(DATA / "tonga_gdp.csv", index=False, float_format="%.15g")
