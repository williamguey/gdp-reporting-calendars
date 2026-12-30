"""Vary the wind field, Irma exposure and GDP labels of the six unbenchmarked events."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parent))
from panelreg import read, sample, basis, proj, KS, RES
from e12_influence import weights


def matched(e,t):
    """Match by economy and track ID first, then nearest genesis within five days.
    Deterministic one-to-one ties, as some track IDs changed between releases.
    """
    def genesis(s):
        return pd.to_datetime(s.str[:7],format='%Y%j')
    t = t.copy()
    d = e[e.sid.str[:4].astype(int).between(1975,2015)].copy()
    t['start'],d['start'] = genesis(t.sid),genesis(d.sid)
    z = t.merge(d[['iso3','sid','start']],on='iso3',suffixes=('_t',''))
    z['distance'] = (z.start-z.start_t).dt.days.abs()
    z.loc[z.sid==z.sid_t,'distance'] = -1
    z = z[z.distance<=5].sort_values(['distance','sid','sid_t'])
    z = z.drop_duplicates(['iso3','sid_t']).drop_duplicates(['iso3','sid'])
    return d.merge(z[['iso3','sid','sid_t','distance','P64_t']],on=['iso3','sid'],validate='1:1')


def stats(d,m,scenario):
    def lookup(k):
        v = m.groupby(['iso3',k]).P64.sum()
        return np.column_stack([v.reindex(pd.MultiIndex.from_arrays([d.iso3,d.t-j]),fill_value=0.).values for j in KS])
    C,R = lookup('cal'),lookup('rep')
    f = d.fy.to_numpy()
    R[~f] = C[~f]
    ids = set(zip(d.iso3,d.t))
    calendar = set(zip(d.iso3[~f], d.t[~f]))
    i = np.array([(a,b) in ids for a,b in zip(m.iso3,m.cal)])
    j = np.array([(a,b) in ids for a,b in zip(m.iso3,m.rep)])
    move = m.fiscal_reporter & (m.rep!=m.cal) & np.array([(a,b) not in calendar for a,b in zip(m.iso3,m.cal)])
    v = m.P64.where(i|(j & m.supported),0)
    a = dict(scenario=scenario,first=d.t.min(),last=d.t.max(),exposure=v.sum(),moved=v[move].sum(),
             all_share=v[move].sum()/v.sum(), fiscal_share=v[move].sum()/v[m.fiscal_reporter].sum())
    # The transfer regression needs complete exposure at t+2 and at t-3.
    end=2013 if a['last']==2015 else 2019
    a['weight_end']=end
    for drop,keep in [('all',d.t<=end),('no_PRI',(d.iso3!='PRI')&(d.t<=end))]:
        keep=keep.to_numpy()
        z=keep&f
        q=basis(d[z])
        a['lag1_'+drop]=weights(proj(C[z],q),proj(R[z],q))[1]
        q=basis(d[keep])
        fit=lambda X:np.linalg.lstsq(proj(X[keep],q),proj(d.g.to_numpy()[keep],q),rcond=1e-10)[0]
        delta=fit(C)-fit(R)
        a['gap0_'+drop]=delta[KS.index(0)]
        split=lambda X:fit(np.column_stack([X*f[:,None], X*(~f)[:,None]]))
        b=split(C)-split(R)
        a['fiscal_gap0_'+drop],a['fiscal_gap1_'+drop]=b[KS.index(0)],b[KS.index(1)]
        a['n_'+drop]=int(keep.sum())
    return a


def main():
    e=read("events_labeled.csv")
    d=sample(read("obs.csv"))
    t=read("tce_p64.csv")
    b=matched(e,t)
    b[['iso3','sid','sid_t','cal','rep','distance','P64','P64_t']].to_csv(RES/'tce_pairs.csv',index=False)
    rows=[stats(d,e,'baseline')]
    a=d[d.t<=2015].reset_index(drop=True)
    rows.extend([stats(a,e,'own_earlier'),stats(a,b,'own_matched'),stats(a,b.assign(P64=b.P64_t),'TCE_matched')])
    gene=(t.sid.str[:4].astype(int)>=1980)&t.iso3.isin(d.iso3)
    common=(b.sid_t.str[:4].astype(int)>=1980)&b.iso3.isin(d.iso3)
    rows[-1]['tce_coverage']=b.loc[common,'P64_t'].sum()/t.loc[gene,'P64_t'].sum()
    irma=(e.iso3=='PRI')&(e.sid=='2017242N16333')
    assert irma.sum()==1
    rows.append(stats(d,e.assign(P64=e.P64.mask(irma,0.)),'exclude_Irma_PRI'))
    events=pd.read_csv(RES/'coverage_events.csv')
    ix=events[events.iso3.isin(['BGD','WSM','PLW','TON'])]
    assert len(ix)==6
    for iso in ['BGD','WSM','PLW','TON','joint']:
        selected=ix if iso=='joint' else ix[ix.iso3==iso]
        mask=pd.MultiIndex.from_frame(e[['iso3','sid']]).isin(pd.MultiIndex.from_frame(selected[['iso3','sid']]))
        assert mask.sum()==len(selected)
        for shift in (-1,1):
            rows.append(stats(d,e.assign(rep=e.rep+shift*mask),f'{iso}_{shift:+d}'))
    out=pd.DataFrame(rows)
    assert abs(rows[0]['lag1_all']-.7632461369)<1e-8
    out.to_csv(RES/'exposure_scenarios.csv',index=False,float_format='%.10g')
    print(out[['scenario','all_share','fiscal_share','lag1_all','lag1_no_PRI','gap0_all','fiscal_gap1_all','tce_coverage']].round(4).to_string(index=False))

if __name__=='__main__':
    main()
