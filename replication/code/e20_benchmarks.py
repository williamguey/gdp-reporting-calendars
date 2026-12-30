"""Same-sample comparisons of published fiscal growth with end-year and nearby WDI labels."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from panelreg import read,RES

def main():
    w=100*np.expm1(read("obs.csv").set_index(["iso3","t"]).g/100)
    p=read("storm_fiscal.csv")
    events=pd.read_csv(RES/'coverage_events.csv')
    p=p.merge(events[events.iso3.isin(p.iso3)][['iso3','rep','name']].rename(columns={'rep':'label'}),on=['iso3','label'],how='left',validate='1:1')
    assert p.name.notna().sum()==6
    cols=[]
    for k in [-1,0,1]:
        col=f'wdi_{k:+d}'
        p[col]=[w.get((i,y+k),np.nan) for i,y in zip(p.iso3,p.label)]
        cols.append(col)
    p.to_csv(RES/'storm_benchmarks.csv',index=False,float_format='%.10g')
    z=p.dropna(subset=cols)
    err=z[cols].sub(z.national_pct,axis=0)
    rmse=(err**2).groupby(z.iso3).mean()**.5
    rmse['pairs']=z.groupby('iso3').size()
    print(p[p.name.notna()].round(4).to_string(index=False))
    print(rmse)
    rmse.to_csv(RES/'storm_rmse.csv',float_format='%.10g')

if __name__=='__main__':
    main()
