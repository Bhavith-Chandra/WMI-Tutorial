"""v6: same-pipeline controls for the white-noise 'decisive test' of the frequency response.
All single-seed retrains (white-noise actions, span 40) were trained with novel/system/retrain.py; the three Case A
models were trained earlier with experiments/code/train.py and are not reproduced bit-for-bit by the current pipeline
(a replica from data.npz starts identically but its validation loss differs from iteration 0 on). The fair comparison
for the white-noise model is therefore AR(1)-action models from the SAME pipeline: replicas of Case A (seeds 0-2),
no-occluder and off-centre-band models (seeds 0-2), and the span-40 retrain. Same estimator as run_frequency.py.
Also reports each model's first-step push gain G1/h^2 (from occluder_v6.json where available).
Writes experiments/out/v6_frequency.json"""
import sys, json, os
sys.path.insert(0, 'experiments/novel/system')
from common_sys import *
import run_frequency as RF

V6 = 'experiments/out/v6_models'
models = {'white_s0': f'{NEW}/model_white_s0.pt', 'span40_s0': f'{NEW}/model_span40_s0.pt'}
for s in range(3):
    models[f'trained_s{s}'] = f'{OUT}/model_trained_s{s}.pt'
    for t in ('replica', 'noocc', 'xoff'):
        models[f'{t}_s{s}'] = f'{V6}/model_{t}_s{s}.pt'
te = split('test'); W = RF.run_world_and_sims(te)
BANDS = (('high', [2.2, 3.0]), ('mid', [0.6, 1.0, 1.5]), ('low', [0.15, 0.3]))
out = {}
for name, path in models.items():
    if not os.path.exists(path): print('missing', name); continue
    m = load(path); M = RF.run_model(m, te, W)
    rec = {}
    for w in RF.OMEGAS:
        ii = [i for i, r in enumerate(W) if r['omega'] == w]
        Hw = np.concatenate([W[i]['Hw'] for i in ii]); Hm = np.concatenate([M[i]['Hm'] for i in ii]); g = np.concatenate([W[i]['ep'] for i in ii])
        rho = Hm / Hw
        rec[str(w)] = dict(gain_ratio=boot_cluster(np.abs(rho), g), phase_err=boot_cluster(np.angle(rho), g), log_err=boot_cluster(RF.logerr(Hm, Hw), g))
        rec.setdefault('_raw', {})[w] = (RF.logerr(Hm, Hw), g)
    for b, ws in BANDS:
        x = np.concatenate([rec['_raw'][w][0] for w in ws]); g = np.concatenate([rec['_raw'][w][1] for w in ws])
        rec[f'band_{b}'] = boot_cluster(x, g)
    del rec['_raw']; out[name] = rec
    print(name, {b: np.round(rec[f'band_{b}'], 3).tolist() for b, _ in BANDS}, 'phase3', np.round(rec['3.0']['phase_err'], 2).tolist(), flush=True)
fam = {}
for f in ('trained', 'replica', 'noocc', 'xoff'):
    ks = [k for k in out if k.startswith(f + '_s')]
    if ks: fam[f] = {b: [float(np.mean([out[k][f'band_{b}'][0] for k in ks])), float(np.min([out[k][f'band_{b}'][0] for k in ks])), float(np.max([out[k][f'band_{b}'][0] for k in ks]))] for b, _ in BANDS}
out['family_mean_min_max'] = fam
json.dump(out, open('experiments/out/v6_frequency.json', 'w'), indent=1)
print(json.dumps(fam))
