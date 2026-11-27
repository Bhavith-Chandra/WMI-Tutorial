"""Fill novel_system.tex.in with numbers from experiments/out/novel_system.json -> paper_v4/sections_new/novel_system.tex.
Fails loudly if any placeholder is left unfilled."""
import json, re, math
J = json.load(open('experiments/out/novel_system.json'))
O, R, F, Cs, L, H, A = J['oracle'], J['realization'], J['frequency'], J['conservation'], J['lie'], J['headline'], J['anisotropy']


def f(x, nd=2):
    return f'{x:.{nd}f}'


def ci(v, nd=2):
    return f'{v[0]:.{nd}f}\\,[{v[1]:.{nd}f},\\,{v[2]:.{nd}f}]'


def sci(x):
    if x == 0: return '0'
    e = int(math.floor(math.log10(abs(x)))); m = x / 10 ** e
    return f'${m:.1f}\\times10^{{{e}}}$'


def rng(vals, nd=2):
    return f'{min(vals):.{nd}f}--{max(vals):.{nd}f}'


M = R['models']; S = R['simulators']; AS = R['across_seeds']
Fm = F['models']; Fw = F['world']
P = {}
P['or_wide_diff'] = sci(O['m1_wide_markov_maxdiff'])
fb = [b for b in O['m1_bound'] if b['case'] == 'friction_1.1'][0]
P['or_bound_pole'] = f(fb['pole_bound'], 1); P['or_bound_actual'] = f(fb['pole_dist'], 4)
P['or_hk_pole'] = sci(O['m1_hk_pole_err'])
P['or_sv1'] = f(O['m1_hankel_sv_true'][0], 4); P['or_sv2'] = f(O['m1_hankel_sv_true'][1], 4)
P['or_wide_sv3'] = sci(O['m1_wide_hankel_sv'][2])
P['or_nl_diff'] = sci(O['m1_nonlinear_conjugate_markov_maxdiff'])
P['or_tp_free'] = f(O['m1_two_physics']['free_mu'], 4); P['or_tp_forced'] = f(O['m1_two_physics']['forced_mu'], 4)
P['or_wf'] = ', '.join(f(O['m1_wrong_friction'][k]['mu_hat'], 4) for k in ['0.5', '1.0', '2.0'])
P['m1_lesion'] = ci(AS['lesion_ratio|test'], 4)
P['w_sv3'] = f(S['world|test']['hsv3'][0], 3)
P['tp_forced_ratio'] = f(S['planted_two_physics|test']['mu_forced_over_true'][0], 3)
P['tp_free_ratio'] = f(S['planted_two_physics|test']['mu_free_over_true'][0], 3)
P['wf_ratio'] = f(S['planted_wrong_friction|test']['mu_forced_over_true'][0], 3)
P['u_relerr'] = f(max(M[f'untrained_s{s}|test']['rel_markov_err'][0] for s in range(3)), 2)
P['m1_sv2_pt'] = f(AS['hsv2|test'][0]); P['m1_sv3_pt'] = f(AS['hsv3|test'][0], 3); P['m1_sv5_pt'] = f(AS['hsv5|test'][0], 4)
P['m1_g1'] = ci(AS['g1|test']); P['m1_g1_short'] = f(AS['g1|test'][0])
P['m1_relerr'] = ci(AS['rel_markov_err|test']); P['m1_relerr_ho'] = ci(AS['rel_markov_err|heldout'])
P['m1_sv2'] = ci(AS['hsv2|test']); P['m1_sv3'] = ci(AS['hsv3|test'], 3); P['m1_sv5'] = ci(AS['hsv5|test'], 4)
P['m1_cross'] = ci(AS['cross_axis|test'], 3)
P['m1_muF'] = ci(AS['mu_forced|test']); P['m1_muf'] = ci(AS['mu_free|test']); P['m1_mutrue'] = f(AS['mu_true|test'][0])
P['m1_dmu'] = ci(AS['dmu_forced_minus_free|test']); P['m1_dmu_ho'] = ci(AS['dmu_forced_minus_free|heldout'])
P['m1_lin3'] = ci(AS['linearity_0.3|test'], 3); P['m1_lin6'] = ci(AS['linearity_0.6|test'], 3)
P['m1_shift'] = ci(AS['shift_invariance_err|test'], 3)
P['an_far_sv2'] = rng([M[f'trained_s{s}|test']['hsv2_far_never_occ'][0] for s in range(3)]) + ' across seeds, against ' + rng([M[f'trained_s{s}|test']['hsv2'][0] for s in range(3)]) + ' on all starts'
for s in range(3):
    P[f'an_mean_s{s}'] = ci(M[f'trained_s{s}|test']['mean_log_x_over_y'])
    P[f'an_c_s{s}'] = ci(A[f'trained_s{s}|test']['contrast'])
P['an_abs'] = rng([M[f'trained_s{s}|test']['median_abs_log_x_over_y'][0] for s in range(3)])
P['an_c_yband'] = ci(A['yband_s1|test']['contrast'])
P['or_mu2_low'] = f(O['m2']['0.1']['mu2_gain_ratio'], 3)
phi = dict(zip(F['omegas'], F['phi_ar1_normalised']))
P['phi_015'] = f(phi[0.15], 2); P['phi_1'] = f(phi[1.0], 3); P['phi_3'] = f(phi[3.0], 4)
wr = dict(zip(F['omegas'], F['phi_white_over_ar1']))
P['phi_w_over_ar_3'] = f(wr[3.0], 0); P['phi_ar_over_w_015'] = f(1 / wr[0.15], 1)
P['w_bias015'] = f(Fw['0.15']['estimator_vs_exact_gain'][0], 3)
lj = O['m2_ljung']
P['lj_ar_015'] = f(lj['0.9']['rel_err']['0.15']); P['lj_w_015'] = f(lj['0.0']['rel_err']['0.15'])
P['lj_ar_3'] = f(lj['0.9']['rel_err']['3.0']); P['lj_w_3'] = f(lj['0.0']['rel_err']['3.0'])
les = [Fm[f'trained_s{s}'][str(w)]['lesion_ratio'][0] for s in range(3) for w in F['omegas']]
P['f_lesion'] = rng(les, 3)
P['f_half_03'] = f(Fw['0.3']['planted_half_friction_gain'][0], 3); P['f_half_03_ex'] = f(Fw['0.3']['planted_half_friction_exact_gain'][0], 3)
P['f_half_015'] = f(Fw['0.15']['planted_half_friction_gain'][0], 3); P['f_half_015_ex'] = f(Fw['0.15']['planted_half_friction_exact_gain'][0], 3)
P['f_untrained'] = rng([Fm[f'untrained_s{s}'][str(w)]['gain_ratio'][0] for s in range(3) for w in F['omegas']])
FA = F['across_seeds']
P['f_g015'] = ci(FA['gain_ratio|0.15']); P['f_g1'] = ci(FA['gain_ratio|1.0']); P['f_g3'] = ci(FA['gain_ratio|3.0'])
P['f_p1'] = ci(FA['phase_err|1.0']); P['f_p3'] = ci(FA['phase_err|3.0'])
P['f_spread015'] = f(FA['seed_spread_log_gain|0.15']); P['f_spread3'] = f(FA['seed_spread_log_gain|3.0'])
P['f_spearman'] = rng([F['spearman_err_vs_logphi'][f'trained_s{s}'] for s in range(3)])
D = F['decisive_white_noise']
P['d_high_ar'] = ci(D['ar1_seeds|high']); P['d_high_w'] = ci(D['white_s0|high'])
P['d_mid_ar'] = ci(D['ar1_seeds|mid']); P['d_mid_w'] = ci(D['white_s0|mid'])
P['d_low_ar'] = ci(D['ar1_seeds|low']); P['d_low_w'] = ci(D['white_s0|low'])
P['w_p3'] = ci(Fm['white_s0']['3.0']['phase_err']); P['w_g3'] = ci(Fm['white_s0']['3.0']['gain_ratio'])
P['w_g1'] = ci(M['white_s0|test']['g1'])
m3 = O['m3']
P['or_damped_sv'] = f(m3['damped_min_sv'], 3); P['or_pullback'] = sci(m3['gauge_pullback_maxdiff'])
P['or_search0'] = sci(m3['search_mu0.0']['ratios'][0]); P['or_search1'] = f(m3['search_mu1.0']['ratios'][0], 2)
P['or_conj_drift'] = sci(m3['conjugate_invariant_rel_drift'])
P['or_eig05'] = f(m3['planted']['0.5']['eig2'][0], 4)
CA = Cs['across_seeds']; Csim = Cs['simulators']; Cm = Cs['models']
P['c_world5'] = f(Csim['world']['ratio_k5'][0], 3); P['c_half'] = f(Csim['half_friction']['ratio_k5'][0], 3)
for k in [5, 10, 20, 30]: P[f'c_k{k}'] = ci(CA[f'ratio_k{k}'], 3)
P['c_ret'] = ci(CA['retained_speed_k39']); P['c_ret_world'] = f(Csim['world']['retained_speed_k39'][0], 4)
P['c_eig_w1'] = rng([Cm[f'trained_s{s}']['pooled']['w1_10']['eig2'][0] for s in range(3)])
P['c_eig_w2'] = rng([Cm[f'trained_s{s}']['pooled'][w]['eig2'][0] for s in range(3) for w in ['w10_20', 'w20_30']])
P['c_eig_world'] = rng([Csim['world']['pooled'][w]['eig2'][0] for w in ['w1_10', 'w10_20', 'w20_30', 'w30_40']])
P['c_r2_w1'] = rng([Cm[f'trained_s{s}']['pooled']['w1_10']['r2'] for s in range(3)])
P['s40_k20'] = ci(Cm['span40_s0']['ratio_k20'], 3); P['s40_k30'] = ci(Cm['span40_s0']['ratio_k30'], 3); P['s40_ret'] = ci(Cm['span40_s0']['retained_speed_k39'], 3)
P['yb_k20'] = ci(Cm['yband_s1']['ratio_k20'], 3)
P['s40_val'] = sci(J['retrain_logs']['new']['span40_s0']['val_mse'])
P['orig_val'] = sci(float(J['retrain_logs']['original_final']['trained_s0']['val_mse']))
P['lie_aniso'] = f(L['sims']['planted_anisotropic_friction']['rot']['pooled'], 3)
P['lie_u_rot'] = ci(L['across_seeds_untrained']['rot']); P['lie_t_rot'] = ci(L['across_seeds_trained']['rot'])
P['lie_t_tx'] = ci(L['across_seeds_trained']['tx']); P['lie_u_tx'] = ci(L['across_seeds_untrained']['tx'])

src = open('experiments/novel/system/tex/novel_system.tex.in').read()
out = re.sub(r'<<(\w+)>>', lambda m: P[m.group(1)], src)
left = re.findall(r'<<\w+>>', out); assert not left, left
open('paper/sections_new/novel_system.tex', 'w').write(out)
json.dump(P, open('experiments/novel/system/tex/filled_values.json', 'w'), indent=1)
print('filled', len(P))
