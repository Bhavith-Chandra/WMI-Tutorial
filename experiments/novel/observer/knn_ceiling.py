"""Estimator ceiling for the kNN sufficiency index: the same cross-fitted kNN regression applied to the Bayes
belief itself (posterior mean and log variance) as the 'latent'. A latent holding the full Bayes belief would
score this, not 1. Writes out/novel_observer_knn_ceiling.json."""
import sys, json
sys.path.insert(0, 'wmi_audit')
import numpy as np
from wmi_audit import pushball as P
from wmi_audit.novel import observer_core as OC, observer_pushball as OP
OUT = 'experiments/out'
data = P.load_data(f'{OUT}/data.npz'); res = {}
for name, path, fl in [('test_unflagged', f'{OUT}/belief_smc_test.npz', np.load(f'{OUT}/belief_smc_test_flag.npy')),
                       ('heldout_unflagged', f'{OUT}/novel_observer_smc_heldout.npz', None)]:
    B = dict(np.load(path)); fl = B.pop('flag') if fl is None else fl
    B = {k: v[~fl] for k, v in B.items() if k in ('post_m', 'post_v')}
    d = {k: v[:len(fl)][~fl] for k, v in data[name.split('_')[0]].items()}
    N, T = d['mask'].shape; ep, tt = OP.ep_grid(N, T); sel = tt >= OP.T_MIN
    Xb = np.concatenate([B['post_m'], np.log(B['post_v'] + 1e-12)], -1)[sel]
    mh = OC.crossfit_knn(Xb, B['post_m'][sel], ep[sel])
    res[name] = OC.r2(B['post_m'][sel], mh).tolist(); print(name, np.round(res[name], 3))
json.dump(res, open(f'{OUT}/novel_observer_knn_ceiling.json', 'w'), indent=1)
