"""Prepare the five-index comparison and omit the three incomplete GDP windows."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parent))
from e10_weather import P, R, V, RES, SAMPLES, VERSION, at, both, numbers, save


def load(name):
    return pd.read_csv(RES / ("weather_" + name + ".csv"), keep_default_na=False, na_values=[""])


def main():
    a=load('estimates').set_index(['version','sample','term'])
    b=load('transfer').set_index(['version','sample','response'])
    e=load('extremes').set_index(['sample','index','quantity'])
    scopes={'all':'All','affected':'Re-dated economies','selected':'Re-dated rows'}
    fields=['calendar','reporting','difference','se_calendar','se_reporting','se_difference']
    table=[]; plot=[]; checks=[]
    for name,sample in scopes.items():
        for version,tag in [('g_fill',name),('g',name+'_obs')]:
            for j,key in enumerate(V):
                k=VERSION[version],sample,key
                z,t=a.loc[k],b.loc[k]
                assert z.n==t.n and t.economies==z.economies
                row=dict(scope=tag,index=key,n=z.n,economies=z.economies)
                row.update({f:z[f] for f in fields})
                row.update({f'w{l}':t[f'own_lag{l}'] for l in range(3)})
                table.append(row)
    display=save(table,'weather_display').set_index(['scope','index'])
    for key in V:
        for l in (0,1):
            ex=e.loc[scopes['affected'],key,f'weight_lag{l}']
            full=display.loc[('all',key),f'w{l}']
            sub=display.loc[('affected',key),f'w{l}']
            assert abs(ex.full-sub)<1e-9
            plot.append(dict(index=key,lag=l,all=full,affected=sub,min=ex['min'],max=ex['max']))
    save(plot,'weather_plot')
    missing=np.zeros(len(P),bool)
    missing[at]=R[V].isna().any(axis=1)
    assert missing.sum()==3 and R.isna().sum().sum()==15
    for tag,sample in scopes.items():
        mask=SAMPLES[sample]&~missing
        fit=both(mask)
        q,G=numbers(fit),fit[4]
        for j,key in enumerate(V):
            row=dict(scope=tag,index=key,n=mask.sum(),economies=fit[1]['G'])
            row.update({f:q[f][j] for f in fields})
            row.update({f'w{l}':G[j+l*5,j] for l in range(3)})
            checks.append(row)
    check=save(checks,'weather_complete_windows').set_index(['scope','index'])
    delta=check-display.loc[check.index]
    print("Omitted windows:",P.loc[missing,['iso3','year']].values.tolist())
    print("Largest absolute movement by sample:\n",delta[['w0','w1','w2','difference']].abs().groupby(level=0).max())
    print(check.loc['selected'].round(4).to_string())


if __name__=='__main__':
    main()
