"""Keep country-event hurricane-force shares from the separate TCE-DAT wind field."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fetchlib import RAW
from panelreg import DATA

def compact():
    src = pd.read_pickle(RAW/'derived/tce_events.pkl')
    x = src.loc[src.sid.str[:4].astype(int).between(1975,2015),['iso3','sid','P64_t']]
    assert not x.duplicated(['iso3','sid']).any()
    return x.sort_values(['iso3','sid'])

if __name__ == "__main__":
    compact().to_csv(DATA/'tce_p64.csv', index=False, float_format='%.12g',lineterminator='\n')
