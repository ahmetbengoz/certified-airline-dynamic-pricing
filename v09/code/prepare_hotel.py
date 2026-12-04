"""Audit the unmodified Expedia 2013 training archive and preserve query groups.

Public competition data are a selected sample, not a population conversion log.
No inventory quantities are inferred from hotel presence or competitor flags.
"""
import argparse, hashlib, json, shutil, time, zipfile
from pathlib import Path
import duckdb

COLS = ['srch_id','date_time','site_id','visitor_location_country_id',
        'prop_country_id','prop_id','prop_starrating','prop_review_score',
        'prop_brand_bool','prop_location_score1','prop_location_score2',
        'prop_log_historical_price','position','price_usd','promotion_flag',
        'srch_destination_id','srch_length_of_stay','srch_booking_window',
        'srch_adults_count','srch_children_count','srch_room_count',
        'srch_saturday_night_bool','random_bool','click_bool',
        'gross_bookings_usd','booking_bool']

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def prepare(archive,out):
    start=time.perf_counter(); out.mkdir(parents=True,exist_ok=True)
    source=out/'source'; source.mkdir(exist_ok=True)
    csv=source/'train.csv'
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        assert names==['train.csv'],names
        info=z.getinfo('train.csv')
        with z.open(info) as r,csv.open('wb') as w: shutil.copyfileobj(r,w)
    con=duckdb.connect()
    con.execute("SET threads=4")
    con.execute("SET memory_limit='3GB'")
    pq=source/'hotel_rows.parquet'
    columns=','.join(COLS)
    con.execute(f"COPY (SELECT {columns} FROM read_csv(?,header=true,nullstr='NULL',sample_size=100000)) TO ? (FORMAT PARQUET,COMPRESSION ZSTD)",[str(csv),str(pq)])
    con.read_parquet(str(pq)).create_view('r')
    def row(sql):
        cur=con.execute(sql); vals=cur.fetchone()
        return {k[0]:v for k,v in zip(cur.description,vals)}
    raw=row('''SELECT count(*) AS rows,count(distinct srch_id) AS searches,
        count(distinct prop_id) AS properties,min(date_time) AS first_time,max(date_time) AS last_time,
        sum(booking_bool) AS booked_rows,sum(click_bool) AS clicked_rows,
        sum(CASE WHEN price_usd<=0 OR NOT isfinite(price_usd) OR price_usd IS NULL THEN 1 ELSE 0 END) AS invalid_price_rows,
        min(price_usd) AS minimum_price,max(price_usd) AS maximum_price,
        sum(CASE WHEN booking_bool NOT IN (0,1) OR booking_bool IS NULL THEN 1 ELSE 0 END) AS invalid_booking_rows,
        sum(CASE WHEN booking_bool=1 AND click_bool<>1 THEN 1 ELSE 0 END) AS bookings_without_click
        FROM r''')
    con.execute('''CREATE TABLE q AS SELECT srch_id,min(date_time) AS date_time,
        min(site_id) AS site_id,min(srch_destination_id) AS destination,
        min(visitor_location_country_id) AS visitor_country,
        min(srch_length_of_stay) AS nights,min(srch_room_count) AS rooms,
        min(srch_booking_window) AS booking_window,min(random_bool) AS random_bool,
        count(*) AS alternatives,count(distinct prop_id) AS unique_properties,
        sum(booking_bool) AS bookings,sum(click_bool) AS clicks,
        min(price_usd) AS min_price,max(price_usd) AS max_price,
        count(distinct date_time)>1 OR count(distinct site_id)>1
          OR count(distinct srch_destination_id)>1 OR count(distinct srch_room_count)>1
          OR count(distinct srch_length_of_stay)>1 OR count(distinct random_bool)>1
          AS inconsistent_context,
        bool_or(price_usd<=0 OR NOT isfinite(price_usd) OR price_usd IS NULL) AS invalid_price,
        sum(CASE WHEN booking_bool=1 THEN price_usd ELSE 0 END) AS booked_price
        FROM r GROUP BY srch_id''')
    quality=row('''SELECT count(*) AS searches,sum(bookings=1) AS one_booking,
        sum(bookings=0) AS no_booking,sum(bookings>1) AS multiple_bookings,
        sum(clicks=0) AS no_click,sum(clicks=0 AND bookings=0) AS no_click_no_booking,
        sum(alternatives<>unique_properties) AS duplicate_property_searches,
        sum(inconsistent_context) AS inconsistent_context_searches,
        sum(invalid_price) AS invalid_price_searches,
        sum(min_price<10 OR max_price>1000) AS searches_with_price_outside_10_1000,
        sum(nights>14 OR nights<1) AS unusual_night_searches,
        min(alternatives) AS min_alternatives,max(alternatives) AS max_alternatives,
        avg(alternatives) AS mean_alternatives FROM q''')
    con.execute("COPY q TO ? (FORMAT PARQUET,COMPRESSION ZSTD)",[str(out/'searches.parquet')])
    def export(sql,name):
        con.execute(f"COPY ({sql}) TO ? (HEADER,DELIMITER ',')",[str(out/name)])
    export('''SELECT date_time::DATE AS date,count(*) AS searches,sum(bookings=1) AS bookings,
        sum(bookings=0) AS no_booking,sum(clicks=0) AS no_click,avg(alternatives) AS mean_alternatives
        FROM q GROUP BY 1 ORDER BY 1''','daily_counts.csv')
    export('''SELECT site_id,random_bool,count(*) AS searches,sum(bookings=1) AS bookings,
        avg(bookings) AS booking_fraction,avg(alternatives) AS mean_alternatives
        FROM q GROUP BY 1,2 ORDER BY searches DESC''','site_counts.csv')
    export('''SELECT destination,count(*) AS searches,sum(bookings=1) AS bookings,
        count(distinct date_time::DATE) AS days,avg(alternatives) AS mean_alternatives
        FROM q GROUP BY 1 ORDER BY searches DESC''','destination_counts.csv')
    quant=row('''SELECT quantile_cont(date_time,.7) AS split70,quantile_cont(date_time,.85) AS split85,
        quantile_cont(min_price,.01) AS min_price_q01,quantile_cont(max_price,.99) AS max_price_q99 FROM q''')
    meta=dict(archive_sha256=sha(archive),csv_sha256=sha(csv),
        archive_bytes=archive.stat().st_size,csv_bytes=csv.stat().st_size,
        member_crc32=f'{info.CRC:08x}',raw=raw,query_quality=quality,quantiles=quant,
        selected_columns=COLS,interpretation={
        'unit':'released search impression, identified by srch_id',
        'no_booking':'no booking recorded for any released alternative in that impression',
        'selection':'documented click conditioning and booking oversampling; not population conversion',
        'inventory':'no physical inventory quantity or stock trajectory observed',
        'prices':'observational offers; not randomized prices'},seconds=time.perf_counter()-start)
    (out/'source_audit.json').write_text(json.dumps(meta,indent=2,default=str))
    print(json.dumps(meta,indent=2,default=str),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.archive,a.out)
