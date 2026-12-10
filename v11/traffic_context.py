"""Match observed quote contexts to published BTS directional segment totals."""
import argparse
import hashlib
from pathlib import Path
import duckdb
import pandas as pd

CODES={'United Airlines':'UA','Alaska Airlines':'AS','American Airlines':'AA',
       'JetBlue Airways':'B6','Southwest Airlines':'WN','Frontier Airlines':'F9','Delta Air Lines':'DL'}
SNAPSHOT='6c3057a167b367b0d88ae68ea8cd44c06922272d'
def load_segment(directory, year):
    path=directory / f't100_{year}.parquet'
    if not path.exists():
        from urllib.request import urlretrieve
        url=f'https://raw.githubusercontent.com/garycl/AirportData/{SNAPSHOT}/t100_seg/t100_seg_{year}.parquet'
        urlretrieve(url,path)
    print(path.name,hashlib.sha256(path.read_bytes()).hexdigest())
    return duckdb.sql("""
        select year, month, origin, dest, unique_carrier as code,
               sum(passengers) as passengers, sum(seats) as seats,
               sum(departures_performed) as departures
        from read_parquet(?) where class='F' and region='D'
        and seats>0 and departures_performed>0 and origin_country='US' and dest_country='US'
        group by all
        """,params=[str(path)]).df()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.data.mkdir(exist_ok=True,parents=True);a.out.mkdir(exist_ok=True,parents=True)
    segments=pd.concat([load_segment(a.data,y) for y in [2022,2025,2026]]).rename(columns=str.lower)
    cases=pd.read_csv(a.cases).sort_values(['source','key'])
    records=[]
    for i,c in enumerate(cases.itertuples(),1):
        parts=c.key.split('|')
        if c.source=='ATM2026':
            o,d=parts[0].split('-'); code=CODES.get(parts[1]); date=parts[2]
        else:
            o,d,code,date=parts
        date=pd.Timestamp(date)
        years=[('same_year',date.year)]
        if date.year==2026:years.append(('previous_year',2025))
        for mode,year in years:
            records.append(dict(grid=i,source=c.source,match=mode,origin=o,dest=d,code=code,year=year,month=date.month))
    keys=['origin','dest','code','year','month']
    joined=pd.DataFrame(records).merge(segments,on=keys,how='left',validate='many_to_one')
    joined['load']=joined.passengers/joined.seats
    joined['empty_per_departure']=(joined.seats-joined.passengers)/joined.departures
    joined['seat_per_departure']=joined.seats/joined.departures
    joined['matched']=joined.seats.notna()
    rows=[]
    for (source,mode),g in joined.groupby(['source','match']):
        m=g[g.matched]; u=m.drop_duplicates(keys)
        rows.append(dict(source=source,mode=mode,grids=len(g),matched=len(m),cells=len(u),
                         median_cell_load=u.load.median(),median_cell_empty=u.empty_per_departure.median(),
                         median_cell_seats=u.seat_per_departure.median(),
                         pooled_load=u.passengers.sum()/u.seats.sum() if len(u) else None))
    pd.DataFrame(rows).to_csv(a.out/'segment_summary.csv',index=False)
    joined[['grid','source','match','matched','load','empty_per_departure','seat_per_departure']].to_csv(a.out/'segment_grids.csv',index=False)
