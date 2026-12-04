"""Audit the recorded airline availability field on matched consecutive calendar days."""
import argparse
import json
from pathlib import Path
import zipfile
import pandas as pd

def audit(archive, output):
    key=['origin','dest','carrier','flight_date','depart','arrive']
    cols=key+['search_date','min_seats','max_seats','n_quotes','min_fare']
    with zipfile.ZipFile(archive) as source, source.open('selected_quote_panel.csv') as table:
        rows=pd.read_csv(table,usecols=cols,parse_dates=['search_date'])
    rows=rows.sort_values(key+['search_date'])
    assert not rows.duplicated(key+['search_date']).any()
    exact=rows.min_seats.notna() & rows.min_seats.eq(rows.max_seats)
    rows['exact']=exact
    lag=rows.groupby(key,sort=False)[['search_date','min_seats','max_seats','exact','n_quotes','min_fare']].shift()
    day=(rows.search_date-lag.search_date).dt.days.eq(1)
    agree=day & exact & lag.exact.eq(True)
    step=rows.min_seats-lag.min_seats
    def summarize(mask):
        s=step[mask]
        return dict(pairs=len(s),increases=int(s.gt(0).sum()),flat=int(s.eq(0).sum()),decreases=int(s.lt(0).sum()),
                    two_or_more_down=int(s.le(-2).sum()),increase_fraction=float(s.gt(0).mean()))
    record=dict(rows=len(rows),itineraries=rows.groupby(key).ngroups,consecutive_pairs=int(day.sum()),
                nonmissing_both=int((rows.min_seats.notna()&rows.max_seats.notna()).sum()),
                agreed_rows=int(exact.sum()),agreed_zero=int((exact&rows.min_seats.eq(0)).sum()),
                reported_values={str(k):int(v) for k,v in rows.loc[exact,'min_seats'].value_counts().sort_index().items()},
                agreed=summarize(agree),single_quote=summarize(agree & rows.n_quotes.eq(1) & lag.n_quotes.eq(1)),
                same_minimum_fare=summarize(agree & rows.min_fare.eq(lag.min_fare)),
                strict=summarize(agree & rows.n_quotes.eq(1) & lag.n_quotes.eq(1) & rows.min_fare.eq(lag.min_fare)))
    for group in ['agreed','single_quote','same_minimum_fare','strict']:
        a=record[group];assert a['increases']+a['flat']+a['decreases']==a['pairs']
    output.write_text(json.dumps(record,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();audit(a.archive,a.out)
