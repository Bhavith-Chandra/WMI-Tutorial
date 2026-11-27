"""v6 (expert review S4): is the x-y push-gain anisotropy caused by the occluder, or by wall proximity?
The original band sits at the table centre (x in [0.45, 0.55]), so 'near the band' along x also means 'far from the
x-walls'. Here, for every model, per gated start (same gate and Markov-parameter code as run_realization.py):
  L     = log(band-axis gain / other-axis gain) (for the no-occluder model: log(x gain / y gain))
  dband = min over the true 12-step zero-action path of |coordinate - band centre| along the band axis
  wx,wy = min over the path of the distance to the nearest x-wall / y-wall
Analyses: (1) the paper's near(<0.1)-minus-far(>0.2) contrast; (2) OLS of L on [near-band indicator, wx, wy] with
an episode bootstrap (only informative where near-band and wx are not collinear, i.e. the off-centre band);
(3) for the off-centre band, near-minus-far matched on the band-axis wall distance (strata of wx);
(4) for the no-occluder model, the same 'near centre' contrast as the centred-band models (pure wall effect);
(5) per-axis decomposition (log band-axis gain / world, log other-axis gain / world), near minus far.
Models: original x-band seeds 0-2, white and span-40 retrains (x-band), y-band retrain (seed 1), and v6 retrains:
off-centre band x in [0.2, 0.3] (seeds 0-2), no occluder (seeds 0-2), and same-pipeline replicas of Case A (seeds 0-2).
Writes experiments/out/v6_occluder.json"""
import sys, json, os
sys.path.insert(0, 'experiments/novel/system')
from common_sys import *
import run_realization as RR

V6 = 'experiments/out/v6_models'


def v6_data(tag, sp):
    z = np.load(f'{V6}/data_{tag}.npz'); return {k[len(sp) + 1:]: z[k] for k in z.files if k.startswith(sp + '_')}


MODELS = {f'trained_s{s}': (f'{OUT}/model_trained_s{s}.pt', 'x', 0.5, None) for s in range(3)}
MODELS.update({'white_s0': (f'{NEW}/model_white_s0.pt', 'x', 0.5, None), 'span40_s0': (f'{NEW}/model_span40_s0.pt', 'x', 0.5, None),
               'yband_s1': (f'{NEW}/model_yband_s1.pt', 'y', 0.5, 'yband')})
for s in range(3):
    MODELS[f'xoff_s{s}'] = (f'{V6}/model_xoff_s{s}.pt', 'x', 0.25, 'xoff')
    MODELS[f'noocc_s{s}'] = (f'{V6}/model_noocc_s{s}.pt', 'x', 0.5, 'noocc')   # 'band' = the centre line, no occluder
    MODELS[f'replica_s{s}'] = (f'{V6}/model_replica_s{s}.pt', 'x', 0.5, None)   # same-pipeline replica of Case A


def boot_diff(a, b, B=2000, seed=0):
    rng = np.random.default_rng(seed); d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(B)]
    return [float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def ols_boot(y, X, B=2000, seed=0):
    X1 = np.c_[np.ones(len(y)), X]; coef = np.linalg.lstsq(X1, y, rcond=None)[0]
    rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y)); bs.append(np.linalg.lstsq(X1[i], y[i], rcond=None)[0])
    bs = np.array(bs); return dict(coef=coef.tolist(), lo=np.percentile(bs, 2.5, 0).tolist(), hi=np.percentile(bs, 97.5, 0).tolist())


out = {}
for name, (path, ax, centre, dtag) in MODELS.items():
    if not os.path.exists(path): print('missing', name); continue
    m = load(path); ep = (data_for(name, 'test') if dtag in (None, 'yband') else v6_data(dtag, 'test'))
    idx, rec = RR.per_model(name, m, ep, 'test')
    _, St = RR.gate(ep); s0 = ep['states'][idx, RR.T0]
    P = np.concatenate([s0[:, None, :2], St[idx][..., :2]], 1)                    # start + 12-step path
    j = 0 if ax == 'x' else 1
    dband = np.abs(P[..., j] - centre).min(1)
    wx = np.minimum(P[..., 0], 1 - P[..., 0]).min(1); wy = np.minimum(P[..., 1], 1 - P[..., 1]).min(1)
    wband, wother = (wx, wy) if ax == 'x' else (wy, wx)
    L = rec['log_x_over_y'] * (1 if ax == 'x' else -1)
    lb = rec['log_x_over_true'] if ax == 'x' else rec['log_y_over_true']; lo_ = rec['log_y_over_true'] if ax == 'x' else rec['log_x_over_true']
    near, far = dband < 0.1, dband > 0.2
    r = dict(n=int(len(idx)), n_near=int(near.sum()), n_far=int(far.sum()), band_axis=ax, band_centre=centre,
             occluder=dtag != 'noocc',
             hsv2_median=boot_stat(rec['hsv2']), mean_log_x_over_y=boot_stat(rec['log_x_over_y'], np.mean),
             median_abs_log_x_over_y=boot_stat(np.abs(rec['log_x_over_y'])), g1_median=boot_stat(rec['g1']),
             contrast_near_minus_far=boot_diff(L[near], L[far]),
             per_axis_near_minus_far=dict(band_axis=boot_diff(lb[near], lb[far]), other_axis=boot_diff(lo_[near], lo_[far])),
             corr_near_with_band_axis_wall_dist=float(np.corrcoef(near.astype(float), wband)[0, 1]),
             ols_L_on_near_wband_wother=ols_boot(L, np.c_[near.astype(float), wband, wother]),
             ols_L_on_wband_wother=ols_boot(L, np.c_[wband, wother]))
    # matched on band-axis wall distance: strata of width 0.05 over the overlap of near and far
    bins = np.arange(0, 0.55, 0.05); diffs, ws = [], []
    for lo_b, hi_b in zip(bins[:-1], bins[1:]):
        sel = (wband >= lo_b) & (wband < hi_b)
        a_, b_ = L[sel & near], L[sel & far]
        if len(a_) >= 5 and len(b_) >= 5: diffs.append(a_.mean() - b_.mean()); ws.append(min(len(a_), len(b_)))
    if diffs:
        rng = np.random.default_rng(1); bs = []
        for _ in range(2000):
            dd = []
            for lo_b, hi_b in zip(bins[:-1], bins[1:]):
                sel = (wband >= lo_b) & (wband < hi_b); a_, b_ = L[sel & near], L[sel & far]
                if len(a_) >= 5 and len(b_) >= 5: dd.append(rng.choice(a_, len(a_)).mean() - rng.choice(b_, len(b_)).mean())
            bs.append(np.average(dd, weights=ws))
        r['contrast_matched_on_band_axis_wall_dist'] = [float(np.average(diffs, weights=ws)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        r['matched_n_strata'] = len(diffs); r['matched_n_pairs_weight'] = int(np.sum(ws))
    else:
        r['contrast_matched_on_band_axis_wall_dist'] = None; r['matched_n_strata'] = 0
    out[name] = r
    print(name, r['n_near'], r['n_far'], np.round(r['contrast_near_minus_far'], 3), r['contrast_matched_on_band_axis_wall_dist'],
          'corr(near,wband)=%.2f' % r['corr_near_with_band_axis_wall_dist'], np.round(r['ols_L_on_near_wband_wother']['coef'], 3), flush=True)
# across-seed means for the three-seed families
for fam in ['trained', 'xoff', 'noocc', 'replica']:
    ks = [k for k in out if k.startswith(fam + '_s')]
    if ks:
        out[f'{fam}_mean'] = dict(contrast=float(np.mean([out[k]['contrast_near_minus_far'][0] for k in ks])),
                                  matched=float(np.mean([out[k]['contrast_matched_on_band_axis_wall_dist'][0] for k in ks if out[k]['contrast_matched_on_band_axis_wall_dist']])) if any(out[k]['contrast_matched_on_band_axis_wall_dist'] for k in ks) else None,
                                  seeds=ks)
json.dump(out, open('experiments/out/v6_occluder.json', 'w'), indent=1)
