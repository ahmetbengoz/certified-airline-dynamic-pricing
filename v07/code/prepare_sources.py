"""Audit the complete Airfare Time Machine v3 file; select pre-departure grids.

No prices are interpreted as bookings or remaining seats. Source data are not
redistributed. Requires duckdb, numpy and pandas. Selection uses prices only
35--90 days before departure and never uses an optimization result.
"""
import argparse, hashlib, itertools, json, zipfile
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

SALT = 'incidence-audit-v6|'

def prepare(archive, out):
    out.mkdir(parents=True, exist_ok=True)
    raw = out / 'source'
    raw.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extract('flight_prices.parquet', raw)
    p = str((raw / 'flight_prices.parquet').resolve())
    con = duckdb.connect()
    con.execute('SET threads=4')
    con.read_parquet(p).create_view('fares')
    audit = dict(zip(['rows', 'routes', 'itineraries', 'search_start', 'search_end',
                     'departure_start', 'departure_end', 'minimum_fare', 'maximum_fare'],
                    con.sql('''SELECT count(*), count(distinct route),
                    count(distinct itinerary_id), min(search_date), max(search_date),
                    min(departure_date), max(departure_date), min(price_usd),
                    max(price_usd) FROM fares''').fetchall()[0]))
    audit['invalid_rows'] = con.sql('''SELECT count(*) FROM fares WHERE
        price_usd IS NULL OR price_usd<=0 OR days_before_departure IS NULL
        OR search_date IS NULL OR departure_date IS NULL
        OR days_before_departure NOT BETWEEN 7 AND 180
        OR date_diff('day',search_date,departure_date)<>days_before_departure
        OR itinerary_id IS NULL OR airline IS NULL OR route IS NULL''').fetchall()[0][0]
    audit['duplicate_itinerary_days'] = con.sql('''SELECT count(*) FROM
        (SELECT itinerary_id,search_date,count(*) n FROM fares GROUP BY ALL HAVING n>1)''').fetchall()[0][0]
    assert audit['invalid_rows']==0 and audit['duplicate_itinerary_days']==0
    con.execute('''CREATE TEMP TABLE eligible_flights AS SELECT route,airline,
        departure_date,itinerary_id,count(*) n,count(distinct price_usd) np
        FROM fares WHERE stops=0 AND days_before_departure BETWEEN 35 AND 90
        AND departure_date BETWEEN DATE '2026-07-01' AND DATE '2026-09-30'
        GROUP BY ALL HAVING n>=35 AND np>=3''')
    contexts = con.sql('''SELECT route,airline,departure_date,count(*) flights
        FROM eligible_flights GROUP BY ALL HAVING flights>=2''').df()
    audit['eligible_contexts'] = len(contexts)
    contexts['key'] = contexts[['route','airline','departure_date']].astype(str).agg('|'.join,axis=1)
    contexts['hash'] = contexts.key.map(lambda s:hashlib.sha256((SALT+s).encode()).hexdigest())
    contexts['month'] = pd.to_datetime(contexts.departure_date).dt.strftime('%Y-%m')
    chosen = contexts.sort_values('hash').groupby(['route','month']).head(1)
    con.register('selected_contexts', chosen)
    panel = con.sql('''SELECT f.* FROM fares f JOIN selected_contexts c
        USING(route,airline,departure_date) JOIN eligible_flights e
        USING(route,airline,departure_date,itinerary_id)
        WHERE f.stops=0 AND f.days_before_departure BETWEEN 35 AND 90''').df()
    cases = []
    skipped_grid = 0
    for key,g in panel.groupby(['route','airline','departure_date'],sort=True):
        flights = [(k,dict(zip(v.search_date.astype(str),v.price_usd.astype(float))))
                   for k,v in g.groupby('itinerary_id',sort=True)]
        pairs=[]
        for (f1,a),(f2,b) in itertools.combinations(flights,2):
            common=sorted(a.keys()&b.keys())
            pairs.append((-len(common),f1,f2,a,b,common))
        _,f1,f2,a,b,common = min(pairs,key=lambda x:x[:3])
        assert len(common)>=14
        prices=np.array([a[d] for d in common]+[b[d] for d in common])
        grid=np.unique(np.quantile(prices,[.1,.35,.65,.9],method='nearest'))
        if len(grid)<3:
            skipped_grid+=1
            continue
        cases.append(dict(route=key[0],airline=key[1],departure_date=str(key[2].date()),
                          flight1=f1,flight2=f2,common_days=len(common),
                          anchor=float(np.median(prices)),grid=json.dumps(grid.tolist())))
    d=pd.DataFrame(cases)
    d.to_csv(out/'atm_cases.csv',index=False)
    audit.update(cases=len(d),case_routes=d.route.nunique(),selection_salt=SALT,
                 selected_strata=len(chosen),skipped_quantile_grids=skipped_grid,
                 period='2026-07-01 through 2026-09-30',grid_days_before_departure=[35,90],
                 common_days=d.common_days.describe().to_dict(),
                 grid_sizes=d.grid.map(lambda s:len(json.loads(s))).value_counts().to_dict(),
                 archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                 source_version=3,
                 source_url='https://www.kaggle.com/datasets/pooyanayebi/airfare-time-machine-us-flight-prices',
                 observed_fields='offered prices and schedules only; no purchases, no-purchases or inventory')
    (out/'atm_audit.json').write_text(json.dumps(audit,indent=2,default=str))
    print(json.dumps(audit,indent=2,default=str),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();prepare(a.archive,a.out)
