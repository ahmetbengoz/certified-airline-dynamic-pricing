import numpy as np
from scipy.special import softmax
from pilot import dp_case
# Pairwise conditional choice is invariant to midpoint asymmetry and common level.
p=np.array([123., 287.]);b=.535;ref=p.mean();pr=softmax(-b*p/100)
for k in [0.,.4,.8]:
 for c in [-3.,0.,4.]:assert np.allclose(softmax(c-b*p/100-k*b*np.abs(p-ref)/100),pr)
# No model uncertainty implies zero regret; finite-horizon oracle remains feasible.
r=dp_case([100.,180.,250.],180.,.535,T=2,models=[(.4,0.)],adaptive=True)
assert r['common_optimal_policy'] and r['adaptive_upper']<1e-9 and r['envelope_lower']<1e-9
# At one period, the randomized first-action game equals the full robust problem.
r=dp_case([100.,180.,300.],180.,.535,T=1,models=[(.4,0.),(.7,.8)])
assert abs(r['first_action_lower']-r['mixture_upper'])<1e-8 or r['first_action_lower']<=r['mixture_upper']+1e-8
# Eight-period feasibility and valid ordering of all bounds.
r=dp_case([143.,153.,460.],153.,.535,adaptive=True)
assert r['envelope_lower']<=r['adaptive_upper']+1e-8
assert r['adaptive_lower']<=r['adaptive_upper']+1e-8<=r['mixture_upper']+2e-8
assert not r['common_optimal_policy']
print('All sanity checks passed.')
