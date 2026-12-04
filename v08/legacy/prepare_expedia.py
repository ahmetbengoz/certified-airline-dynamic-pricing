"""Full-file audit and deterministic quote-panel extraction. No raw-data upload."""
import argparse, csv, hashlib, json, sqlite3, sys, zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
import pandas as pd

COLS = ['legId','searchDate','flightDate','startingAirport','destinationAirport',
        'segmentsAirlineCode','segmentsDepartureTimeEpochSeconds','segmentsArrivalTimeEpochSeconds',
        'segmentsCabinCode','isNonStop','isBasicEconomy','isRefundable','totalFare','seatsRemaining']
KEY = ['origin','dest','carrier','flight_date','depart','arrive','search_date']
GROUP = ['origin','dest','carrier','flight_date']
VERSION = '1.0.0'

@contextmanager
def source(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = [x for x in z.namelist() if x.lower().endswith('.csv') and not x.startswith('__MACOSX/')]
            matches = [x for x in names if Path(x).name.lower() == 'itineraries.csv']
            if len(matches)==1: name=matches[0]
            elif len(names)==1: name=names[0]
            else: raise ValueError(f'Cannot select unique CSV: {names}')
            with z.open(name) as f: yield f, name
    elif path.suffix.lower()=='.csv':
        with path.open('rb') as f: yield f, path.name
    else: raise ValueError('Select the Kaggle ZIP or itineraries.csv (not a 7z archive).')

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def export(con, sql, path, args=()):
    cur=con.execute(sql,args)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow([d[0] for d in cur.description]); w.writerows(cur)

def run(path,out,chunk_size,per_stratum):
    out.mkdir(parents=True,exist_ok=False)
    db=out/'local_quotes.sqlite'
    con=sqlite3.connect(db)
    con.execute('PRAGMA journal_mode=DELETE'); con.execute('PRAGMA synchronous=NORMAL')
    con.execute('''CREATE TABLE quotes(origin TEXT,dest TEXT,carrier TEXT,flight_date TEXT,
        depart INTEGER,arrive INTEGER,search_date TEXT,min_fare REAL,max_fare REAL,
        n_quotes INTEGER,min_seats REAL,max_seats REAL,PRIMARY KEY(origin,dest,carrier,flight_date,depart,arrive,search_date)) WITHOUT ROWID''')
    upsert='''INSERT INTO quotes VALUES (?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET
        min_fare=min(quotes.min_fare,excluded.min_fare),max_fare=max(quotes.max_fare,excluded.max_fare),
        n_quotes=quotes.n_quotes+excluded.n_quotes,
        min_seats=CASE WHEN quotes.min_seats IS NULL THEN excluded.min_seats WHEN excluded.min_seats IS NULL THEN quotes.min_seats ELSE min(quotes.min_seats,excluded.min_seats) END,
        max_seats=CASE WHEN quotes.max_seats IS NULL THEN excluded.max_seats WHEN excluded.max_seats IS NULL THEN quotes.max_seats ELSE max(quotes.max_seats,excluded.max_seats) END'''
    counts=Counter(); routes=Counter(); cabins=Counter()
    with source(path) as (f,member):
        for d in pd.read_csv(f,usecols=COLS,dtype=str,chunksize=chunk_size,keep_default_na=False,encoding='utf-8-sig',on_bad_lines='error'):
            counts['raw_rows']+=len(d)
            routes.update(d.groupby(['startingAirport','destinationAirport']).size().to_dict())
            cabins.update(d['segmentsCabinCode'].value_counts().to_dict())
            for k,v in [('isNonStop','true'),('segmentsCabinCode','coach'),('isBasicEconomy','false'),('isRefundable','false')]:
                d=d[d[k].str.strip().str.lower()==v].copy(); counts['after_'+k]+=len(d)
            d=d.rename(columns={'startingAirport':'origin','destinationAirport':'dest','segmentsAirlineCode':'carrier','flightDate':'flight_date','searchDate':'search_date','segmentsDepartureTimeEpochSeconds':'depart','segmentsArrivalTimeEpochSeconds':'arrive'})
            for k in ['depart','arrive','totalFare','seatsRemaining']: d[k]=pd.to_numeric(d[k],errors='coerce')
            sd=pd.to_datetime(d.search_date,format='%Y-%m-%d',errors='coerce'); fd=pd.to_datetime(d.flight_date,format='%Y-%m-%d',errors='coerce'); lead=(fd-sd).dt.days
            valid=(lead.between(0,365)&d.totalFare.between(.01,1e6)&d.depart.between(1,4e9)&d.arrive.between(1,4e9)&(d.arrive>d.depart)&d.origin.str.fullmatch('[A-Z]{3}')&d.dest.str.fullmatch('[A-Z]{3}')&d.carrier.str.fullmatch('[A-Z0-9]{2}')&(d.origin!=d.dest))
            counts['invalid_after_filters']+=int((~valid).sum()); d=d[valid].copy(); counts['eligible_raw_rows']+=len(d)
            d['seatsRemaining']=d.seatsRemaining.where(d.seatsRemaining.between(0,1000))
            if len(d):
                agg=d.groupby(KEY,sort=False).agg(min_fare=('totalFare','min'),max_fare=('totalFare','max'),n_quotes=('totalFare','size'),min_seats=('seatsRemaining','min'),max_seats=('seatsRemaining','max')).reset_index()
                con.executemany(upsert,agg.itertuples(index=False,name=None)); con.commit()
            print(f"Scanned {counts['raw_rows']:,} rows; eligible {counts['eligible_raw_rows']:,}",flush=True)
    if counts['eligible_raw_rows']==0: raise ValueError('No eligible quotes. Inspect cabin/boolean encoding before changing filters.')
    n,sumq=con.execute('SELECT count(*),sum(n_quotes) FROM quotes').fetchone(); assert sumq==counts['eligible_raw_rows']
    counts['daily_quote_keys']=n
    export(con,'SELECT origin,dest,carrier,CAST(julianday(flight_date)-julianday(search_date) AS INTEGER) AS lead_days,count(*) AS daily_keys,sum(n_quotes) AS raw_quotes,avg(min_fare) AS mean_lowest_quote,min(min_fare) AS min_quote,max(max_fare) AS max_quote FROM quotes GROUP BY 1,2,3,4 ORDER BY 1,2,3,4',out/'market_lead_summary.csv')
    # Full eligible population: >=7 dates with at least two distinct scheduled departures.
    con.execute('''CREATE TABLE contexts AS SELECT origin,dest,carrier,flight_date,count(*) AS common_search_days FROM (SELECT origin,dest,carrier,flight_date,search_date FROM quotes GROUP BY 1,2,3,4,5 HAVING count(DISTINCT depart)>=2) GROUP BY 1,2,3,4 HAVING count(*)>=7''')
    export(con,'SELECT * FROM contexts ORDER BY 1,2,3,4',out/'eligible_contexts.csv')
    strata=defaultdict(list)
    for r in con.execute('SELECT * FROM contexts'):
        strata[(*r[:3],r[3][:7])].append(r)
    selected=[]
    for group,rr in sorted(strata.items()):
        rr.sort(key=lambda r:hashlib.sha256(('20261202|'+ '|'.join(r[:4])).encode()).hexdigest()); selected.extend(rr[:per_stratum])
    con.execute('CREATE TABLE chosen(origin TEXT,dest TEXT,carrier TEXT,flight_date TEXT,common_search_days INTEGER,PRIMARY KEY(origin,dest,carrier,flight_date)) WITHOUT ROWID');con.executemany('INSERT INTO chosen VALUES (?,?,?,?,?)',selected);con.commit()
    export(con,'SELECT * FROM chosen ORDER BY 1,2,3,4',out/'selected_contexts.csv')
    export(con,'SELECT q.* FROM chosen c JOIN quotes q USING(origin,dest,carrier,flight_date) ORDER BY q.origin,q.dest,q.carrier,q.flight_date,q.depart,q.arrive,q.search_date',out/'selected_quote_panel.csv')
    con.close()
    with (out/'raw_route_counts.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['origin','dest','raw_rows']);w.writerows([(*r,n) for r,n in sorted(routes.items())])
    meta={'script_version':VERSION,'source_file':path.name,'source_member':member,'source_bytes':path.stat().st_size,'source_sha256':sha256(path),'counts':dict(counts),'raw_cabin_counts':dict(cabins),'eligible_contexts':sum(map(len,strata.values())),'strata':len(strata),'selected_contexts':len(selected),'per_stratum':per_stratum,'seed':'20261202','filters':'nonstop, coach, nonbasic, nonrefundable; valid prices/dates/schedule; >=7 search dates with >=2 distinct departure times','identity':'schedule proxy: route/carrier/date/departure and arrival epoch; not confirmed flight number','notes':'Offer prices only, not transactions. SeatsRemaining is not verified physical inventory. Minimum fare across same schedule and day within defined fare restrictions; taxes included. No random raw-row sampling.'}
    (out/'audit.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    with zipfile.ZipFile(out/'EXPEDIA_RESULTS.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.iterdir()):
            if p.suffix in ('.csv','.json'): z.write(p,p.name)
    print('SUCCESS:',out/'EXPEDIA_RESULTS.zip',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',nargs='?');p.add_argument('--output');p.add_argument('--chunk-size',type=int,default=200000);p.add_argument('--per-stratum',type=int,default=2);a=p.parse_args()
    if not a.input:
        import tkinter as tk
        from tkinter import filedialog
        root=tk.Tk(); root.withdraw(); a.input=filedialog.askopenfilename(title='Select Expedia ZIP or itineraries.csv',filetypes=[('ZIP or CSV','*.zip *.csv'),('All files','*.*')]); root.destroy()
        if not a.input: sys.exit('No input selected.')
    path=Path(a.input).resolve();out=Path(a.output).resolve() if a.output else Path(__file__).resolve().parent/'expedia_output'
    run(path,out,a.chunk_size,a.per_stratum)
