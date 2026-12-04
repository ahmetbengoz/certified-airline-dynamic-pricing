"""Combine the 142 retained ATM grids and an equal-sized Expedia hash sample."""
import argparse,hashlib
from pathlib import Path
import pandas as pd

def run(out):
    a=pd.read_csv(out/'atm_cases.csv');a['source']='ATM2026'
    a['key']=a[['route','airline','departure_date']].astype(str).agg('|'.join,axis=1)
    e=pd.read_csv(out/'expedia'/'cases.csv');e['source']='Expedia2022'
    e['key']=e[['origin','dest','carrier','flight_date']].astype(str).agg('|'.join,axis=1)
    e['hash']=e.key.map(lambda s:hashlib.sha256(('price-validation-v6|'+s).encode()).hexdigest())
    e=e.sort_values('hash').head(len(a))
    pd.concat([a[['source','key','anchor','grid']],e[['source','key','anchor','grid']]],
              ignore_index=True).to_csv(out/'study_cases.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.out)
