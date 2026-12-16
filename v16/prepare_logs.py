"""Construct an eligible menu file from the original Expedia competition training ZIP."""
import argparse
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path
import duckdb

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    with args.archive.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='5e897db57975c6da1f7c1c455b806e9b3a8349362556cd0aeb800b2d639e9efa'
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(args.archive) as z:
        assert z.namelist()==['train.csv']
        path=Path(tmp)/'train.csv'
        with z.open('train.csv') as r,path.open('wb') as w:shutil.copyfileobj(r,w)
        con=duckdb.connect()
        con.execute("SET threads=2")
        con.execute("SET memory_limit='1GB'")
        con.execute("""COPY (SELECT srch_id,min(date_time) AS event_time,
          min(random_bool) AS randomized,median(price_usd) AS menu_price,sum(booking_bool) AS booked,
          sum(booking_bool*price_usd) AS displayed_credit,
          max(CASE WHEN booking_bool=1 THEN gross_bookings_usd END) AS booked_amount FROM read_csv(?,header=true,nullstr='NULL')
          GROUP BY srch_id HAVING min(random_bool)=max(random_bool) AND min(srch_room_count)=1
          AND max(srch_room_count)=1 AND min(srch_length_of_stay)=1 AND max(srch_length_of_stay)=1
          AND count(price_usd)=count(*) AND min(price_usd)>=10 AND max(price_usd)<=1000
          AND sum(click_bool)>0 AND sum(booking_bool) IN (0,1)
          ORDER BY event_time,srch_id) TO ? (FORMAT PARQUET)""",[str(path),str(args.out)])
