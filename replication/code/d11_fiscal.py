"""Official real growth for reporting labels around six major storm exposures."""
from pathlib import Path
import re,sys
import pandas as pd
import pymupdf,openpyxl
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fetchlib import RAW
from panelreg import DATA

def extract():
    rows=[]
    def store(iso,yr,g,source,loc):
        rows.append(dict(iso3=iso,label=yr,national_pct=g,source=source,location=loc))
    # Bangladesh Bureau of Statistics, Fifty Years, printed p.146.
    with pymupdf.open(RAW/'bbs-long/bbs.pdf') as d:
        t=d[175].get_text()
    assert 'Table 18:' in t
    for yr,g in re.findall(r'(\d{4})-\d{2}\s+-?[\d.]+\s+(-?[\d.]+)',t):
        if 1981<=int(yr)+1<=2019:
            store('BGD',int(yr)+1,float(g),'bbs-long','Table 18 p.146')
    # Tonga, Budget Statements for the year ending June 2004, printed p.83.
    with pymupdf.open(RAW/'ton-budget/budget.pdf') as d:
        t=d[84].get_text().splitlines()
    assert ''.join(t[13].split())=='RealGDP' and t[4]=='1997/98'
    for yr,g in zip(t[4:9],t[14:19]):
        store('TON',int(yr[:4])+1,float(g),'ton-budget','Table 1 p.83')
    with pymupdf.open(RAW/'plw_review_fy2018/doc.pdf') as d:
        t=' '.join(d[11].get_text().split())
    assert 'growth of 4.4 and 10.1' in t and 'grow by 0.8' in t and 'contracted by a large 3.5' in t and 'grew by 1.7' in t
    for yr,g in enumerate([4.4,10.1,.8,-3.5,1.7],2014):
        store('PLW',yr,g,'plw_review_fy2018','PDF p.12')
    # Purchasers' prices, after taxes less subsidies. Do not substitute value added.
    w=openpyxl.load_workbook(RAW/'wsm-dec/tables.xlsx',read_only=True,data_only=True)
    s=w['Tab 9']
    assert "GDP year ended June" in s['A1'].value
    for k in range(13,24):
        yr=int(str(s.cell(3,k).value)[:4])+1
        g=s.cell(44,k).value
        if yr<=2019:
            store('WSM',yr,g,'wsm-dec','Tab 9 row 44')
    w.close()
    return pd.DataFrame(rows)

if __name__=='__main__':
    extract().to_csv(DATA/'storm_fiscal.csv',index=False,float_format='%.12g')
