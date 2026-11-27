"""v6: pool out/v6_shapley_dyn_s{0,1,2}.json across seeds (mean of seed means; hierarchical bootstrap, seeds then
episodes). Writes out/v6_shapley_dyn.json"""
import json, numpy as np
R = [json.load(open(f'experiments/out/v6_shapley_dyn_s{s}.json')) for s in range(3)]
keys = list(R[0]['per_episode']); rng = np.random.default_rng(0); out = dict(n_per_seed=R[0]['n'], pooled={}, per_seed={})
def hier(arrs, B=2000):
    v = []
    for _ in range(B):
        ss = rng.integers(0, 3, 3); v.append(np.mean([arrs[s][rng.integers(0, len(arrs[s]), len(arrs[s]))].mean() for s in ss]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
for k in keys:
    arrs = [np.array(r['per_episode'][k]) for r in R]
    out['pooled'][k] = [float(np.mean([a.mean() for a in arrs]))] + hier(arrs); out['per_seed'][k] = [float(a.mean()) for a in arrs]
for k in keys:
    if k == 'model': continue
    arrs = [np.array(r['per_episode']['model']) - np.array(r['per_episode'][k]) for r in R]
    out['pooled']['gain_' + k] = [float(np.mean([a.mean() for a in arrs]))] + hier(arrs)
out['friction_readout_rmse'] = [r['friction_readout_rmse'] for r in R]; out['bayes_mean_rmse'] = [r['bayes_mean_rmse'] for r in R]
json.dump(out, open('experiments/out/v6_shapley_dyn.json', 'w'), indent=1)
for k, v in out['pooled'].items(): print(k, np.round(v, 4))
print(out['friction_readout_rmse'], out['bayes_mean_rmse'])
