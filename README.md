# Can GDP Reporting Calendars Make Economic Shocks Appear Delayed? Evidence from Tropical Cyclones and Weather Shocks

William Guey, Ziyi Qiao, Vitor de Moura, Daniel Jose, Rashik Jahangir and José Orlando Gomes

## Replication

Run from the repository root with Python 3.12.

~~~sh
python -m pip install -r replication/requirements.txt
python -I replication/run_all.py 4 6
~~~

The offline run writes estimates, LaTeX tables and PDF figures to `replication/results/`. Install Latin Modern Roman to match the figures’ typeface. Omit `4 6` to rebuild from source downloads (about 1.5 GB).

## Data availability

[Analysis data](replication/data/) · [GDP reporting calendar](replication/data/windows.csv) · [Original sources, checksums and terms](replication/source_manifest.csv)

GDP growth uses [World Bank](https://doi.org/10.57966/6rwy-0b07), [UNdata](https://data.un.org/Host.aspx?Content=UNdataUse), OECD and IMF series. We aggregate the IMF’s [Quarterly National Accounts](https://api.imf.org/external/sdmx/2.1/data/IMF.STA,QNEA/.B1GQ.Q...Q?startPeriod=1950-Q1) over alternative reporting periods and use [World Economic Outlook](https://api.imf.org/external/sdmx/2.1/data/IMF.RES,WEO/.NGDP_RPCH.A?startPeriod=1980) growth rates. [IMF terms](https://www.imf.org/en/about/copyright-and-terms).

Cyclone exposure uses [IBTrACS](https://www.ncei.noaa.gov/products/international-best-track-archive), [TCE-DAT](https://doi.org/10.5880/PIK.2017.008) and [GeoNames](https://www.geonames.org/). The five weather indices are adapted from [Nguyen et al. (2026)](https://doi.org/10.5281/zenodo.20675989) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
