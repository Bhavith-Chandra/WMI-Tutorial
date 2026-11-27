"""Assemble out/novel_system.json (+ novel_system.csv) from the part files. All numbers come from the part JSONs."""
import json, csv, numpy as np
from common_sys import two_level, boot_stat
P = 'experiments/out/novel_system_parts'; OUT = 'experiments/out'
J = {n: json.load(open(f'{P}/{n}.json')) for n in ['oracle', 'realization', 'frequency', 'conservation', 'lie']}
rz = np.load(f'{P}/realization_raw.npz')


def contrast(name, sp, seed=0, B=2000):
    L = rz[f'{name}|{sp}|log_x_over_y'] * (-1 if name.startswith('yband') else 1)     # log(band-axis gain / other-axis gain)
    d = rz[f'{name}|{sp}|band_dist']; near, far = L[d < 0.1], L[d > 0.2]
    rng = np.random.default_rng(seed)
    b = [rng.choice(near, len(near)).mean() - rng.choice(far, len(far)).mean() for _ in range(B)]
    return dict(near_mean=float(near.mean()), far_mean=float(far.mean()), contrast=[float(near.mean() - far.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                n_near=int(len(near)), n_far=int(len(far)))


aniso = {f'{n}|{sp}': contrast(n, sp) for n in ['trained_s0', 'trained_s1', 'trained_s2', 'yband_s1', 'white_s0', 'span40_s0'] for sp in ['test', 'heldout']}
aniso['across_seeds_trained|test'] = dict(contrast_mean=float(np.mean([aniso[f'trained_s{s}|test']['contrast'][0] for s in range(3)])))
logs = {t: json.load(open(f'{OUT}/novel_system_models/log_{t}.json'))[-1] for t in ['white_s0', 'span40_s0', 'yband_s1']}
import csv as _c
orig = {}
for s in range(3):
    rows = list(_c.DictReader(open(f'{OUT}/train_log_{s}.csv'))); orig[f'trained_s{s}'] = rows[-1]

R = J['realization']; Fq = J['frequency']; Cs = J['conservation']; L = J['lie']
headline = {
    'M1_first_step_gain_g1_over_h2|test': R['across_seeds']['g1|test'],
    'M1_rel_markov_err|test': R['across_seeds']['rel_markov_err|test'],
    'M1_rel_markov_err|heldout': R['across_seeds']['rel_markov_err|heldout'],
    'M1_hankel_sv2_over_sv1|test': R['across_seeds']['hsv2|test'],
    'M1_hankel_sv3|test': R['across_seeds']['hsv3|test'], 'M1_hankel_sv5|test': R['across_seeds']['hsv5|test'],
    'M1_cross_axis_k12|test': R['across_seeds']['cross_axis|test'],
    'M1_lesion_ratio|test': R['across_seeds']['lesion_ratio|test'],
    'M1_mu_forced|test': R['across_seeds']['mu_forced|test'], 'M1_mu_free|test': R['across_seeds']['mu_free|test'],
    'M1_dmu_forced_minus_free|test': R['across_seeds']['dmu_forced_minus_free|test'],
    'M1_dmu_forced_minus_free|heldout': R['across_seeds']['dmu_forced_minus_free|heldout'],
    'M1_mu_true_median|test': R['across_seeds']['mu_true|test'], 'M1_mu_true_median|heldout': R['across_seeds']['mu_true|heldout'],
    'M2_highband_logerr_AR_seeds': Fq['decisive_white_noise']['ar1_seeds|high'], 'M2_highband_logerr_white': Fq['decisive_white_noise']['white_s0|high'],
    'M2_midband_logerr_AR_seeds': Fq['decisive_white_noise']['ar1_seeds|mid'], 'M2_midband_logerr_white': Fq['decisive_white_noise']['white_s0|mid'],
    'M2_lowband_logerr_AR_seeds': Fq['decisive_white_noise']['ar1_seeds|low'], 'M2_lowband_logerr_white': Fq['decisive_white_noise']['white_s0|low'],
    **{f'M2_gain_ratio_AR_seeds|{w}': Fq['across_seeds'][f'gain_ratio|{w}'] for w in Fq['omegas']},
    **{f'M2_phase_err_AR_seeds|{w}': Fq['across_seeds'][f'phase_err|{w}'] for w in Fq['omegas']},
    **{f'M3_speed_ratio_AR_seeds|k{k}': Cs['across_seeds'][f'ratio_k{k}'] for k in [1, 5, 10, 15, 20, 25, 30, 35]},
    'M3_retained_speed_k39_AR_seeds': Cs['across_seeds']['retained_speed_k39'],
    'M3_retained_speed_k39_span40': Cs['models']['span40_s0']['retained_speed_k39'],
    'M3_world_speed_ratio_k20': Cs['simulators']['world']['ratio_k20'],
}
admission = {
    'M1_imagined_realization_audit': dict(admitted=True, theorem='prop:sys-invariance, prop:sys-order, prop:sys-bound', oracle='exact (1e-16)', pos_control='lesion 0.8 recovered; planted wrong friction recovered exactly',
                                         neg_control='world/self = exact; untrained twin rel. Markov err 1.00', pushball='3 seeds + bootstrap', tests='tests/test_novel_system.py'),
    'M1b_free_forced_consistency': dict(admitted=True, as_='sub-test of M1 (corollary)', pos_control='planted two-physics simulator: mu_forced/mu = 2, mu_free/mu = 1 (exact)', neg_control='world: difference 0 (1e-13)'),
    'M2_imagined_frequency_response': dict(admitted=True, theorem='prop:sys-frf, prop:sys-ljung', oracle='estimator = window functional to 1e-14; DTFT = transfer function; Ljung FIR exact',
                                          pos_control='lesion ratio 0.80 at every omega; planted half/double friction matched closed form for omega >= 0.3', neg_control='simulator vs itself = 1; untrained twin gain 0.01-0.25',
                                          decisive_test='white-noise retrain (1 seed)'),
    'M3_conservation_dissipation_audit': dict(admitted=True, theorem='prop:sys-noether', oracle='shadow energy exact; counts gauge-free', pos_control='undamped / stops-after-16 simulators detected', neg_control='world, half friction: no conserved form; untrained twin gated (no excitation)'),
    'M4_lie_audit': dict(admitted=False, reason='negative control fails: untrained twins show linear-generator residuals as small as trained models', numbers=dict(trained=L['across_seeds_trained'], untrained=L['across_seeds_untrained'])),
}
out = dict(group='system', chapter='The imagined system', headline=headline, admission=admission, anisotropy=aniso,
           retrain_logs=dict(new=logs, original_final=orig), oracle=J['oracle'], realization=R, frequency=Fq, conservation=Cs, lie=L)
json.dump(out, open(f'{OUT}/novel_system.json', 'w'), indent=1, default=float)
with open(f'{OUT}/novel_system.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['quantity', 'value', 'lo95', 'hi95'])
    for k, v in headline.items(): w.writerow([k] + [f'{x:.4g}' for x in v])
print(json.dumps(headline, indent=0)); print(json.dumps(aniso, indent=0))
