"""Return a three-way decision for each grid at a user-supplied minimum gain."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TOLERANCE = 1e-7  # fractional oracle regret


def intervals(designs, attainable):
    keys = ['grid','source']
    required = keys+['shoppers','incumbent_itinerary','incumbent_login','floor_itinerary','floor_login']
    if designs[required].isna().any().any() or designs.duplicated(keys+['shoppers']).any():
        raise ValueError('Missing or duplicate design rows.')
    if not designs.groupby(keys).shoppers.agg(lambda x: set(x)==set(range(25))).all():
        raise ValueError('Each grid must contain every fixed allocation, 0 to 24 labels.')
    designs = designs.copy()
    designs['ceiling'] = np.minimum(designs.incumbent_itinerary-designs.floor_itinerary,
                                    designs.incumbent_login-designs.floor_login)
    bounds = designs.groupby(keys,as_index=False).ceiling.max()
    frame = attainable[keys+['shoppers','margin']].merge(bounds,on=keys,validate='one_to_one',how='outer')
    if frame.isna().any().any() or (frame.margin > frame.ceiling + TOLERANCE).any():
        raise ValueError('Missing grid or inconsistent inner and outer bounds.')
    return frame


def decide(frame, threshold_pp):
    if not np.isfinite(threshold_pp) or threshold_pp < 0:
        raise ValueError('Specify a finite nonnegative threshold in percentage points.')
    threshold = threshold_pp / 100
    out = frame.copy()
    out['threshold_pp'] = threshold_pp
    out['decision'] = np.select([out.margin>threshold+TOLERANCE,out.ceiling<threshold-TOLERANCE],
                                 ['qualifies','ruled_out'],default='unresolved')
    out = out.rename(columns={'margin':'lower_pp','ceiling':'upper_pp','shoppers':'candidate_labels'})
    out[['lower_pp','upper_pp']] *= 100
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--designs',type=Path,default=HERE/'design_bounds.csv')
    p.add_argument('--attainable',type=Path,default=HERE.parent/'v14/assurance_grids.csv')
    p.add_argument('--threshold-pp',type=float,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    answer=decide(intervals(pd.read_csv(a.designs),pd.read_csv(a.attainable)),a.threshold_pp)
    answer.to_csv(a.out,index=False)
    print(answer.decision.value_counts().to_string())
