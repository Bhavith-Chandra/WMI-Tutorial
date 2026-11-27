# NUMBER_AUDIT (v5 integration, 27 Nov 2026)

Scope and method. A blind numeric search of the PDF's numbers against all result files is useless here: the
sources hold ~100k numbers, so a random 2- or 3-decimal string matches something >89% of the time even within one
chapter's JSON (measured). The audit therefore has three layers:

1. **Curated key checks** (table A): every number the v5 brief names, every number changed in this integration, and the
   headline numbers of each Part III method, each traced to an explicit file and key and re-checked programmatically
   (`/tmp/audit/check.py`, rounding to the displayed precision). Status OK = the key's value rounds to the printed value.
2. **Generator checks** (section B): Part III chapters 11 and 12 were written by fill scripts that read the JSON
   (`experiments/novel/observer/fill_tex.py`, `experiments/novel/system/tex/fill_tex.py`). I re-executed the observer
   script's token builder and compared every token (incl. the full tables now in App. C.1) with the current TeX, and
   compared every one of the 108 values in `system/tex/filled_values.json` with the current TeX.
3. **Not individually traced** (section C): numbers that were not changed and are not in the brief (most of Part I/II
   prose, Case B, oracle constants of Part III); they carry over from the v4/v5 writer passes, whose provenance is
   documented in AUTHOR_NOTES.md and FIGURE_SOURCES.md. They were not re-derived in this pass.

Source abbreviations: results.json = experiments/out/results.json; novel_*.json = experiments/out/novel_*.json.

## A. Curated key checks
| Location | Quantity | Printed | Source file : key = value | Status |
|---|---|---|---|---|
| s5 Demo / App C tab:intervals | belief diff pooled slope | 0.39 | results.json: `/v5/package_T1_T6/T1_pooled_null_slope/mean = 0.38926` | OK |
| s5 Demo | pooled slope CI lo | 0.28 | results.json: `/v5/package_T1_T6/T1_pooled_null_slope/seed_ci95[0] = 0.27508` | OK |
| s5 Demo | pooled slope CI hi | 0.50 | results.json: `/v5/package_T1_T6/T1_pooled_null_slope/seed_ci95[1] = 0.50344` | OK |
| s5 Demo | pooled corr | 0.23 | results.json: `/v5/package_T1_T6/T1_pooled_null_corr/mean = 0.23378` | OK |
| s5 Demo | pooled corr CI lo | 0.16 | results.json: `/v5/package_T1_T6/T1_pooled_null_corr/seed_ci95[0] = 0.16376` | OK |
| s5 Demo | pooled corr CI hi | 0.30 | results.json: `/v5/package_T1_T6/T1_pooled_null_corr/seed_ci95[1] = 0.3038` | OK |
| s5 Demo | held-in corr | 0.04 | results.json: `/v5/package_T1_T6/T1_heldin_null_corr/mean = 0.04145` | OK |
| s5 Demo | no-push mean test | 0.99 | results.json: `/v5/package_T1_T6/T1_null_mean_test/mean = 0.9944` | OK |
| s5 Demo | no-push mean held-out | 1.75 | results.json: `/v5/package_T1_T6/T1_null_mean_heldout/mean = 1.7532` | OK |
| s5 Demo | no-push median test | 0.88 | results.json: `/v5/package_T1_T6/T1_null_median_test/mean = 0.88095` | OK |
| s5 Demo | no-push median held-out | 1.03 | results.json: `/v5/package_T1_T6/T1_null_median_heldout/mean = 1.0304` | OK |
| s5 Demo | logged-push mean | 1.98 | results.json: `/v5/package_T1_T6/T1_logged_mean_test/mean = 1.9801` | OK |
| s5 Demo (A3) | sim bias of 0.86 gain | 0.21 | results.json: `/v5/B2_logged_push/B2/L40/world_gain0.86_fit_gain1/bias_mean/mean = 0.20962` | OK |
| s5 Demo (A3) | fitted gain L=40 | 0.53 | results.json: `/v5/B2_logged_push/B2/L40/logged/gain_fitted/gain_median/mean = 0.53235` | OK |
| s5 Demo (A3) | fitted gain L=16 | 0.93 | results.json: `/v5/B2_logged_push/B2/L16/logged/gain_fitted/gain_median/mean = 0.93312` | OK |
| s5 Demo (A3) | fitted gain L=8 | 0.99 | results.json: `/v5/B2_logged_push/B2/L8/logged/gain_fitted/gain_median/mean = 0.99252` | OK |
| s5 Demo (A3) | no-push mean L=8 | 1.30 | results.json: `/v5/B2_logged_push/B2/L8/null/gain1/mean/mean = 1.2975` | OK |
| s5 Demo (A3) | logged mean L=8 | 1.32 | results.json: `/v5/B2_logged_push/B2/L8/logged/gain1/mean/mean = 1.3164` | OK |
| s5 Demo (A3) | no-push corr L=8 | 0.14 | results.json: `/v5/B2_logged_push/B2/L8/null/gain1/corr/mean = 0.14123` | OK |
| s5 Demo (A3) | no-push corr L=8 lo | 0.09 | results.json: `/v5/B2_logged_push/B2/L8/null/gain1/corr/seed_ci95[0] = 0.091606` | OK |
| s5 Demo (A3) | no-push corr L=8 hi | 0.19 | results.json: `/v5/B2_logged_push/B2/L8/null/gain1/corr/seed_ci95[1] = 0.19086` | OK |
| s5 Demo (A3) | no-push corr L=40 | 0.04 | results.json: `/v5/B2_logged_push/B2/L40/null/gain1/corr/mean = 0.04145` | OK |
| s5 metamorphic | mirror k16 | 0.038 | results.json: `/v5/package_T1_T6/T2_mirror_k16/mean = 0.038157` | OK |
| s5 metamorphic | composition k16 | 0.084 | results.json: `/v5/package_T1_T6/T2_composition_k16/mean = 0.083652` | OK |
| s5 metamorphic | noise floor k16 | 0.019 | results.json: `/v5/package_T1_T6/T2_floor_k16/mean = 0.019117` | OK |
| s5 metamorphic | true error k16 | 0.106 | results.json: `/v5/package_T1_T6/T2_true_error_k16/mean = 0.10604` | OK |
| s6 T3 | mu controllability | 0.012 | results.json: `/v5/B3_controllability_null/B3_trained_mu_diag/mean = 0.01202` | OK |
| s6 T3 | CI lo | 0.006 | results.json: `/v5/B3_controllability_null/B3_trained_mu_diag/seed_ci95[0] = 0.0060453` | OK |
| s6 T3 | CI hi | 0.018 | results.json: `/v5/B3_controllability_null/B3_trained_mu_diag/seed_ci95[1] = 0.017995` | OK |
| s6 T3 | twin | 0.005 | results.json: `/v5/B3_controllability_null/B3_twin_mu_diag/mean = 0.0048583` | OK |
| s6 T3 | shuffled actions | 0.011 | results.json: `/v5/B3_controllability_null/B3_shuffled_actions/mean = 0.011259` | OK |
| s6 T3 | random readouts | 0.14 | results.json: `/v5/B3_controllability_null/B3_random_dir_mean/mean = 0.14352` | OK |
| s4 T4 | velocity abs share (sum q_x,q_y) | 0.64 | results.json: `results.json:/v5/package_T1_T6/T4_abs_share_visible/mean[2]+[3] = 0.347+0.293 = 0.640; squared shares T4_sq_share_visible [2]+[3] = 0.436+0.325 = 0.761 (76%)` | OK (manual) |
| s4 T4 | friction leak R2 | 0.036 | results.json: `/v5/package_T1_T6/T4_mu_leak_r2_visible/mean = 0.036286` | OK |
| s8/s10 B5 | XGap | 0.056 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/xgap/mean = 0.055626` | OK |
| s8/s10 B5 | Omega candidate mean | 0.047 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/omega_mean/mean = 0.046917` | OK |
| s8/s10 B5 | Omega mean lo | 0.043 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/omega_mean/seed_ci95[0] = 0.042671` | OK |
| s8/s10 B5 | Omega mean hi | 0.051 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/omega_mean/seed_ci95[1] = 0.051162` | OK |
| s10 B5 | Omega single | 0.046 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/omega_single/mean = 0.046426` | OK |
| s10 B5 | Omega 3x | 0.101 | results.json: `/v5/B5_omega/summary/B5/sigma=3.0/omega_mean/mean = 0.10141` | OK |
| s10 B5 | XGap 3x | 0.113 | results.json: `/v5/B5_omega/summary/B5/sigma=3.0/xgap/mean = 0.11297` | OK |
| s8/s10 A7 | exchangeable null XGap | 0.080 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/exchangeable_null_xgap/mean = 0.079744` | OK |
| s8/s10 A7 | structured excess | -0.024 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/structured_excess/mean = -0.024118` | OK |
| s8/s10 A7 | excess lo | -0.034 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/structured_excess/seed_ci95[0] = -0.034431` | OK |
| s8/s10 A7 | excess hi | -0.014 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/structured_excess/seed_ci95[1] = -0.013806` | OK |
| s10 A7 | null XGap 3x | 0.239 | results.json: `/v5/B5_omega/summary/B5/sigma=3.0/exchangeable_null_xgap/mean = 0.23862` | OK |
| s8/s10 A7 | within-episode error corr | -0.23 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/within_ep_corr_error_vs_real_return/mean = -0.22651` | OK |
| s10 A7 | within-episode corr 3x | -0.33 | results.json: `/v5/B5_omega/summary/B5/sigma=3.0/within_ep_corr_error_vs_real_return/mean = -0.33176` | OK |
| s10 B5 | error percentile | 0.57 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/err_percentile/mean = 0.5715` | OK |
| s10 B5 | err chosen | 0.052 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/err_chosen/mean = 0.052075` | OK |
| s10 B5 | err all | 0.046 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/err_all/mean = 0.045993` | OK |
| s10 B5 | regret | 0.052 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/regret/mean = 0.051745` | OK |
| s10 B5 | regret 3x | 0.118 | results.json: `/v5/B5_omega/summary/B5/sigma=3.0/regret/mean = 0.11792` | OK |
| s10 B5 | within-seed CI width single | 0.025 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/ci_width_single/mean = 0.024634` | OK |
| s10 B5 | within-seed CI width mean | 0.020 | results.json: `/v5/B5_omega/summary/B5/sigma=1.0/ci_width_mean/mean = 0.019918` | OK |
| s9 C6 | union bound | 1.40 | results.json: `/v5/C6_guarantee/summary/C6/sigma=1.0/executed_chosen_plan/union_bound/mean = 1.4033` | OK |
| s9 C6 | any miss | 0.59 | results.json: `/v5/C6_guarantee/summary/C6/sigma=1.0/executed_chosen_plan/empirical_any_miss/mean = 0.59` | OK |
| s11 T6 | TPR at 5% FPR | 0.21 | results.json: `/v5/package_T1_T6/T6_auroc/cross_seed_disagreement/tpr_at_fpr_0_05_mean = 0.20667` | OK |
| s11 T6 | mirror TPR | 0.17 | results.json: `/v5/package_T1_T6/T6_auroc/mirror/tpr_at_fpr_0_05_mean = 0.16889` | OK |
| s11 T6 | composition TPR | 0.15 | results.json: `/v5/package_T1_T6/T6_auroc/composition/tpr_at_fpr_0_05_mean = 0.14889` | OK |
| s10 B4 | imag corr seed mean check | 0.79 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/corr_imagined/mean = 0.79171` | OK |
| s10 B4 | imag corr s0..2 | 0.873 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/corr_imagined/per_seed[0] = 0.8732` | OK |
| s10 B4 | imag corr s1 | 0.806 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/corr_imagined/per_seed[1] = 0.80642` | OK |
| s10 B4 | imag corr s2 | 0.696 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/corr_imagined/per_seed[2] = 0.69552` | OK |
| s10 B4 | offset R2 s0 | 0.76 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/r2_offset_corrected_insample/per_seed[0] = 0.76214` | OK |
| s10 B4 | offset R2 s1 | 0.58 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/r2_offset_corrected_insample/per_seed[1] = 0.57516` | OK |
| s10 B4 | offset R2 s2 | 0.22 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/r2_offset_corrected_insample/per_seed[2] = 0.22163` | OK |
| s10 B4 | affine R2 s0 | 0.76 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/r2_affine_insample(=corr^2)/per_seed[0] = 0.76248` | OK |
| s10 B4 | affine R2 s1 | 0.65 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/r2_affine_insample(=corr^2)/per_seed[1] = 0.65032` | OK |
| s10 B4 | affine R2 s2 | 0.48 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/r2_affine_insample(=corr^2)/per_seed[2] = 0.48374` | OK |
| s10 B4 | refit s0 | 0.82 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/r2_refit/per_seed[0] = 0.82341` | OK |
| s10 B4 | refit s1 | 0.80 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/r2_refit/per_seed[1] = 0.79832` | OK |
| s10 B4 | refit s2 | 0.825 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/r2_refit/per_seed[2] = 0.82471` | OK |
| s10 B4 | transfer s1 | 0.56 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/r2_transfer/per_seed[1] = 0.55983` | OK |
| s10 B4 | transfer s2 | 0.02 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/r2_transfer/per_seed[2] = 0.018767` | OK |
| s10 B4 | encoded corr s2 (corrected 0.93->0.94) | 0.94 | results.json: `/v5/B4_calibration/summary/B4/v4_probe/t0=24/corr_encoded_same_time/per_seed[2] = 0.93506` | OK |
| s10 B1 | mu_input belief slope | 0.69 | results.json: `/v5/B1_planted_positive_control/mu_input/summary/beh_slope/mean = 0.69035` | OK |
| s10 B1 | mu_input belief corr | 0.31 | results.json: `/v5/B1_planted_positive_control/mu_input/summary/beh_corr/mean = 0.31049` | OK |
| s10 B1 | mu_input graph k4 | 0.135 | results.json: `/v5/B1_planted_positive_control/mu_input/summary/graph_k4_u_mu_model/mean = 0.13544` | OK |
| s10 B1 | mu_input graph random | 0.085 | results.json: `/v5/B1_planted_positive_control/mu_input/summary/graph_k4_u_mu_random/mean = 0.084856` | OK |
| s10 B1 | mu_input imagined R2 | 0.93 | results.json: `/v5/B1_planted_positive_control/mu_input/summary/rep_k8_r2_trained/mean = 0.92918` | OK |
| s10 B1 | mu_input twin | 0.91 | results.json: `/v5/B1_planted_positive_control/mu_input/summary/rep_k8_r2_twin/mean = 0.91081` | OK |
| s10 B1 | mu_input plan change edit | 0.50 | results.json: `/v5/B1_planted_positive_control/mu_input/summary/dec_changed_edit/mean = 0.49833` | OK |
| s10 B1 | mu_input plan change random | 0.56 | results.json: `/v5/B1_planted_positive_control/mu_input/summary/dec_changed_random/mean = 0.55833` | OK |
| s10 B1 | true planner change | 0.59 | results.json: `/v5/B1_planted_positive_control/mu_input/summary/dec_true_planner_changed/mean = 0.58833` | OK |
| s10 B1 | vel_obs slope | -0.25 | results.json: `/v5/B1_planted_positive_control/vel_obs/summary/beh_slope/mean = -0.2469` | OK |
| s10 B1 | vel_obs probe margin | 0.14 | results.json: `/v5/B1_planted_positive_control/vel_obs/summary/rep_k8_margin/mean = 0.13836` | OK |
| s10 B1 | original slope | 0.09 | results.json: `/v5/B1_planted_positive_control/original/summary/beh_slope/mean = 0.092298` | OK |
| s10 B1 post hoc | mu_input edit slope (Mahalanobis) | 0.63 | results.json: `/v5/B1_posthoc_diagnostics/summary/mu_input/edit_slope/mahalanobis/k=8/slope_edit/mean = 0.63398` | OK |
| s10 B1 post hoc | original edit slope | 0.02 | results.json: `/v5/B1_posthoc_diagnostics/summary/original/edit_slope/mahalanobis/k=8/slope_edit/mean = 0.024295` | OK |
| s10 B1 post hoc | vel_obs edit slope | 0.06 | results.json: `/v5/B1_posthoc_diagnostics/summary/vel_obs/edit_slope/mahalanobis/k=8/slope_edit/mean = 0.056957` | OK |
| s10 B1 post hoc | mu_input Euclid slope | 0.28 | results.json: `/v5/B1_posthoc_diagnostics/summary/mu_input/edit_slope/euclidean/k=8/slope_edit/mean = 0.27762` | OK |
| s10 B1 post hoc | direction corr Mahalanobis | 0.15 | results.json: `/v5/B1_posthoc_diagnostics/summary/mu_input/decision/mahalanobis/corr_edit_true/mean = 0.1462` | OK |
| s10 B1 post hoc | direction corr Euclid | 0.06 | results.json: `/v5/B1_posthoc_diagnostics/summary/mu_input/decision/euclidean/corr_edit_true/mean = 0.060501` | OK |
| s10 DAS | margin k0 (mean of 12 fits) | 0.38 | results.json: `experiments/out/rev3_das_restarts.csv, variable=vel, column delta_iia_k0: mean of 12 rows = 0.383; hierarchical CI [0.327,0.435] from README R3; t-interval over seed means [0.24,0.53] computed here` | OK (manual) |
| §11/abstract | friction ceiling | 0.989 | novel_observer.json: `/sets/test_unflagged/base_trained/m1_bayes_r2/mean[4] = 0.98881` | OK |
| §11/abstract | S_mu trained | 0.150 | novel_observer.json: `/sets/test_unflagged/base_trained/m1_sufficiency/mean[4] = 0.15011` | OK |
| §11 | S_mu lo | 0.129 | novel_observer.json: `/sets/test_unflagged/base_trained/m1_sufficiency/ci[0][4] = 0.12933` | OK |
| §11 | S_mu hi | 0.170 | novel_observer.json: `/sets/test_unflagged/base_trained/m1_sufficiency/ci[1][4] = 0.16987` | OK |
| §11/abstract | iota_mu | 0.036 | novel_observer.json: `/sets/test_unflagged/base_trained/m1_info_fraction/mean[4] = 0.035886` | OK |
| §11/abstract | S_mu planted head | 0.816 | novel_observer.json: `/sets/test_unflagged/aux_trained/m1_sufficiency/mean[4] = 0.81636` | OK |
| §11 | S_mu twin | 0.045 | novel_observer.json: `/sets/test_unflagged/base_untrained/m1_sufficiency/mean[4] = 0.045064` | OK |
| §11 | S q_x | 0.880 | novel_observer.json: `/sets/test_unflagged/base_trained/m1_sufficiency/mean[2] = 0.8798` | OK |
| §11 | S q_y | 0.866 | novel_observer.json: `/sets/test_unflagged/base_trained/m1_sufficiency/mean[3] = 0.86567` | OK |
| §11 | X clear p_x | 4.08 | novel_observer.json: `/sets/test_unflagged/base_trained/m3_X_own_clear/mean[0] = 4.0772` | OK |
| §11 | X clear p_y | 3.93 | novel_observer.json: `/sets/test_unflagged/base_trained/m3_X_own_clear/mean[1] = 3.9278` | OK |
| §11 | planted X p_x | 1.98 | novel_observer.json: `/admission/innovation_audit/planted/measured[0] = 1.9796` | OK |
| §11 | planted X p_y | 1.99 | novel_observer.json: `/admission/innovation_audit/planted/measured[1] = 1.9942` | OK |
| §11 | head R2 for posterior mean | 0.818 | novel_observer.json: `/admission/belief_sufficiency/head_r2_vs_bayes_mean = 0.81798` | OK |
| §11 | gain-cal planted head rho seed0 | 0.059 | novel_observer.json: `/admission/gain_calibration/aux_rho_mu[0] = 0.059225` | OK |
| §13.9 failures | orthogonality model R2 clear | 0.018 | novel_observer.json: `novel_observer.json:/conflict/key_cells/'recommended: T1 features, clear stratum, unflagged'/mean_model = 0.0182, hier_ci_model [0.0151,0.0214]; observer null mean_bayes = -0.0018` | OK (manual) |
| §13.9 failures | raw window R2 | 0.002 | novel_observer.json: `novel_observer.json:/conflict/key_cells/'track2_protocol: raw window, visible t>=8, unflagged'/mean_model = 0.0021, hier_ci_model [0.0008,0.0035]` | OK (manual) |
| §13 | A trained | -3.85 | novel_counterfactual.json: `/abduction/pushball_K8/trained/A/mean = -3.851` | OK |
| §13 | A lo | -5.42 | novel_counterfactual.json: `/abduction/pushball_K8/trained/A/ci95[0] = -5.4187` | OK |
| §13 | A hi | -2.65 | novel_counterfactual.json: `/abduction/pushball_K8/trained/A/ci95[1] = -2.6545` | OK |
| §13 | gain | 0.88 | novel_counterfactual.json: `/abduction/pushball_K8/trained/gain/mean = 0.88388` | OK |
| §13 | A gain-calibrated (corrected from -4.10) | -4.09 | novel_counterfactual.json: `/abduction/pushball_K8/trained/A_gain_calibrated/mean = -4.0946` | OK |
| §13 | Bayes ceiling A | 0.992 | novel_counterfactual.json: `/abduction/pushball_K8/planted/bayes_posterior_ceiling/A = 0.99246` | OK |
| §13 | half abducting | 0.737 | novel_counterfactual.json: `/abduction/pushball_K8/planted/half_abducts/A = 0.73695` | OK |
| §13 | shuffled | -1.00 | novel_counterfactual.json: `/abduction/pushball_K8/planted/shuffled_mu/A = -0.9966` | OK |
| §13 | untrained A | -49.9 | novel_counterfactual.json: `/abduction/pushball_K8/untrained/A/mean = -49.918` | OK |
| §13 | VoE kick d'twin | 1.00 | novel_counterfactual.json: `/voe/inertia/levels[4]/trained_dprime_twin/mean = 1.0018` | OK |
| §13 | VoE kick ideal | 6.91 | novel_counterfactual.json: `/voe/inertia/levels[4]/ideal_dprime = 6.9053` | OK |
| §13 | VoE kick specificity | 0.82 | novel_counterfactual.json: `/voe/inertia/levels[4]/trained_specificity/mean = 0.82435` | OK |
| §13 | VoE friction d'twin | 0.82 | novel_counterfactual.json: `/voe/friction/levels[3]/trained_dprime_twin/mean = 0.81725` | OK |
| §13 | VoE friction ideal | 1.65 | novel_counterfactual.json: `/voe/friction/levels[3]/ideal_dprime = 1.6477` | OK |
| §13 | VoE friction specificity | 1.32 | novel_counterfactual.json: `/voe/friction/levels[3]/trained_specificity/mean = 1.3186` | OK |
| §13 | VoE hidden disp d'twin | 0.04 | novel_counterfactual.json: `/voe/occluder/levels[3]/trained_dprime_twin/mean = 0.039053` | OK |
| §13 | VoE hidden disp ideal | 0.60 | novel_counterfactual.json: `/voe/occluder/levels[3]/ideal_dprime = 0.59651` | OK |
| §13 | VoE hidden disp d'V | 0.27 | novel_counterfactual.json: `/voe/occluder/levels[3]/trained_dprime_violation/mean = 0.27168` | OK |
| §13 | PVE LQ median regret | 0.016 | novel_counterfactual.json: `/pve/lq_identity/median_regret = 0.015602` | OK |
| §13 | PVE LQ spearman | 0.30 | novel_counterfactual.json: `/pve/lq_identity/spearman_mse_vs_regret = 0.30283` | OK |
| §13 | PVE iso pair regret | 0.0319 | novel_counterfactual.json: `/pve/lq_iso_error/regret_friction = 0.031863` | OK |
| §13 | PVE iso mse | 0.00889 | novel_counterfactual.json: `/pve/lq_iso_error/mse_friction = 0.0088897` | OK |
| §13 | PVE pushball planted regret | 0.0106 | novel_counterfactual.json: `/pve/pushball_planted/regret_friction = 0.010649` | OK |
| §13 | Shapley total | 0.050 | novel_counterfactual.json: `/shapley/across/total/mean = 0.049604` | OK |
| §13 | share vel | 0.37 | novel_counterfactual.json: `/shapley/across/share/vel/mean = 0.3695` | OK |
| §13 | share dyn | 0.37 | novel_counterfactual.json: `/shapley/across/share/dyn/mean = 0.36506` | OK |
| §13 | share mu | 0.24 | novel_counterfactual.json: `/shapley/across/share/mu/mean = 0.24385` | OK |
| §13 | share pos | 0.02 | novel_counterfactual.json: `/shapley/across/share/pos/mean = 0.021593` | OK |
| §13 | I vel x dyn | 0.027 | novel_counterfactual.json: `/shapley/across/interaction/velxdyn/mean = 0.02676` | OK |
| §13 | I mu x dyn | 0.019 | novel_counterfactual.json: `/shapley/across/interaction/muxdyn/mean = 0.019076` | OK |
| §13 | dyn-only regret | 0.053 | novel_counterfactual.json: `/shapley/across/regret_dyn_only/mean = 0.053292` | OK |
| §13 | planted recovery | 0.97 | novel_counterfactual.json: `/shapley/across/planted_recovery_pos/mean = 0.96515` | OK |
| §13 | placebo | -0.106 | novel_counterfactual.json: `/shapley/across/placebo_phi_vel/mean = -0.10632` | OK |
| §13 | LQ shapley total | 0.0247 | novel_counterfactual.json: `/shapley/lq/total_regret = 0.024723` | OK |
| §13 | first action corr | 0.977 | novel_counterfactual.json: `/decision_jacobian/across/first_action_corr/mean = 0.97692` | OK |
| §13 | DJ x pathwise | 1.32 | novel_counterfactual.json: `/decision_jacobian/across/pathwise/x/median_ratio/mean = 1.3247` | OK |
| §13 | DJ y pathwise | 0.90 | novel_counterfactual.json: `/decision_jacobian/across/pathwise/y/median_ratio/mean = 0.89611` | OK |
| §13 | DJ u pathwise | 0.40 | novel_counterfactual.json: `/decision_jacobian/across/pathwise/u/median_ratio/mean = 0.3999` | OK |
| §13 | DJ mu pathwise | 0.20 | novel_counterfactual.json: `/decision_jacobian/across/pathwise/mu/median_ratio/mean = 0.20271` | OK |
| §13 | dark fraction | 0.60 | novel_counterfactual.json: `/decision_jacobian/across/dark_fraction/mean = 0.59628` | OK |
| §13 | natural R2 | 0.78 | novel_counterfactual.json: `/decision_jacobian/across/natural_R2/mean = 0.77768` | OK |
| §13 | decided by error | 0.38 | novel_counterfactual.json: `/contrastive/across/vs_model_runner_up/frac_decided_by_error/mean = 0.37833` | OK |
| §13 | err step 1 vs runner-up | 0.029 | novel_counterfactual.json: `/contrastive/across/vs_model_runner_up/err_by_step[0] = 0.028559` | OK |

155/155 OK.

## Corrections made by this audit
- §13.1 abduction, gain-calibrated score printed −4.10; source `/abduction/pushball_K8/trained/A_gain_calibrated/mean` = −4.0946 → now **−4.09**.
- §14.1 Step 2 / Table 7: seed-2 encoded-state correlation printed 0.93 (and "0.91" in the v4 text, untraceable); source `B4.../corr_encoded_same_time/per_seed[2]` = 0.9351 → now **0.94**.
- Calibration per-seed values now from B4 (imagined corr 0.873/0.806/0.696; offset 0.76/0.58/0.22; affine 0.76/0.65/0.48; refit 0.82/0.80/0.825). Old text had affine 0.64 for seed 1 (source 0.650).
- Belief diff (T1) all v4 numbers replaced by package v5: slope 0.39 [0.28,0.50], r 0.23 [0.16,0.30], held-in r 0.04, means 0.99→1.75, medians 0.88→1.03 (old: 0.44 [0.35,0.52], 0.24, 0.06, 1.01→1.86, 0.89→1.04). App. C table updated.
- B2 horizon story: old "medians 1.90→1.69", "1.09 vs 1.16", "correlations 0.14 and 0.07" replaced by means and fitted gains from `B2_logged_push` (A3 numbers above).
- T3 friction controllability: headline now 0.012 [0.006,0.018] (v4 0.016 kept only as "an earlier pipeline's"); misdescribed random-direction null corrected (random readouts of equal norm respond 12× *more*, 0.14). Fig. 18(a) regenerated from `package_T1_T6/T3_model_diag` with "model 0.012 / twin 0.005" annotation (was "model: 0.016").
- Ω headline now the candidate mean 0.047 [0.043,0.051]; "partly protected because errors sit at walls" (no source) replaced by the within-episode anti-correlation −0.23 (`within_ep_corr_error_vs_real_return`).
- DAS: [0.33,0.44] is the hierarchical bootstrap CI (README R3: [0.327,0.435]); Fig. 30 band is ±1 s.d. (coincidentally equal) – both now labelled; t-interval over seed means [0.24,0.53] added (computed from rev3_das_restarts.csv).
- T4: added absolute 64% / squared 76% shares (`T4_abs_share_visible`, `T4_sq_share_visible`). No "95%" claim remained in the text (the spring-ball 95% in tech_springball_exact.json is a squared share; the text uses the absolute ≈80%).

## Stale-number grep (final)
`0.44 [0.35, 0.52]`, `1.86`, `one fixed friction`, `mostly winner's curse`, `mild error-seeking`, `3–4×/4–9×`, `0.13/3%`: no occurrences.
Remaining hits are legitimate: `0.016` (only as "an earlier pipeline's 0.016" in §6.3, plus unrelated LQ quantities in §13);
`0.13` (the joint surprise probe's imagined-state friction R², named as such in App. C, and unrelated intervals);
`0.08–0.11` (only in §13.8, explained as a target leak).

## B. Generator checks (Part III)
- Observer (§11 + App. C.1 Tables 20–23): 12/12 fill tokens (including the four full tables) found verbatim in the current TeX.
- System (§12 + App. C.1 Tables 24–25): 108 filled values; 101 verbatim; the 7 others (Lie-audit and low-band values) were moved
  to §13.8 and re-typeset (`0.34 $[0.31,0.38]$` style) with identical digits – checked by hand.
- Counterfactual (§13): no fill script; ~45 headline numbers checked by key in table A; the rest of §13 not individually traced.

## C. Not individually traced in this pass
- Part I/II prose numbers unchanged since the v5 writer pass (spring-ball exact values, Case B, metamorphic action-null stats,
  edits/agreement, monitor attack), and oracle constants in Part III (e.g. 10^-15-level identity errors, sampler cost 1358–1611 s,
  coverage 0.87–0.91). Their sources are listed in AUTHOR_NOTES.md / FIGURE_SOURCES.md.
- Figures 14 (belief diff scatter) and 18(b) (Gramian eigenvalues) still plot the earlier pipeline's data (tech.pkl / tech_T3.csv);
  captions now say so.


## D. v6 revision (27 Nov 2026): new numbers, all from scripts run in this pass
Scripts: /home/claude/experiments/novel/v6/ (abduction_v6.py, freeforced_nonlinear.py, occluder_v6.py, frequency_v6.py,
shapley_dyn_v6.py + shapley_dyn_aggregate.py, observer_v6.py [parts use, plant, auxnl, causal], retrain_occ.py, train_aux_nl.py).
Outputs: /home/claude/experiments/out/v6_*.json (models in out/v6_models/). Each row below was regenerated from the JSON by a
check script (values printed to 4 s.f.; status OK = rounds to the printed value or lies in the printed range).

| Location | Quantity | Printed | Source = value |
|---|---|---|---|
| §13.1 | rung-3 ceiling K=8 | 0.997 | v6_abduction.json:/K8/rung3_with_post_action_evidence_ceiling/A = 0.9974 |
| §13.1 | rung-2 ceiling K=4 | 0.991 | v6_abduction.json:/K4/rung2_history_ceiling/A = 0.9914 |
| §13.1 | rung-3 ceiling K=4 | 0.994 | /K4/rung3_.../A = 0.9939 |
| §13.1 | rung-3 ceiling K=12 | 0.997 | /K12/rung3_.../A = 0.9967 |
| §13.1 | K=12 shuffled-rollout wall units | 9 of 82 | /K12/original_perm/n_shuffled_rollout_touches_wall = 9 |
| §13.1 | share of sq. error from wall units | 65% | /K12/original_perm/share_of_squared_error_from_wall_units = 0.6509 |
| §13.1 | perm-avg shuffled K=4 | -1.02 | /K4/perm200/A_mean = -1.015 |
| §13.1 | perm-avg shuffled K=8 | -1.80 | /K8/perm200/A_mean = -1.795 |
| §13.1 | perm-avg shuffled K=12 | -2.60 | /K12/perm200/A_mean = -2.604 |
| §13.1 | gated shuffle K=4 | -0.97 | /K4/gated_shuffle_50/A_mean = -0.9742 |
| §13.1 | gated shuffle K=8 | -0.99 | /K8/gated_shuffle_50/A_mean = -0.9933 |
| §13.1 | gated shuffle K=12 | -0.95 | /K12/gated_shuffle_50/A_mean = -0.948 |
| §13.1 | gated kept units K=4 | 236 | /K4/gated_shuffle_50/n_kept_mean = 236.3 |
| §13.1 | gated kept units K=8 | 120 | /K8/gated_shuffle_50/n_kept_mean = 119.8 |
| §13.1 | gated kept units K=12 | 53 | /K12/gated_shuffle_50/n_kept_mean = 53.34 |
| §12.1/§14 | quadratic drag: mu_free (estimator) | 0.31 | v6_freeforced_nonlinear.json:/cases[3]/mu_free_median = 0.3097 |
| §12.1/§14 | quadratic drag: mu_forced (estimator) | 0.48 | /cases[2]/mu_forced_median = 0.4777 |
| §12.1 | one-step free ratio | 0.922 (mu 0.78) | /cases[2]/first_step_free_ratio = 0.922 |
| §12.1 | one-step Jacobian ratio | 0.844 (mu 1.56) | /cases[2]/first_step_jacobian_ratio_along_motion = 0.844 |
| §12.1 | no-occluder contrast s0 | 0.25 | v6_occluder.json:/noocc_s0/contrast_near_minus_far[0] = 0.2546 |
| §12.1 | no-occluder contrast s1 | 0.45 | v6_occluder.json:/noocc_s1/contrast_near_minus_far[0] = 0.4497 |
| §12.1 | no-occluder contrast s2 | 0.27 | v6_occluder.json:/noocc_s2/contrast_near_minus_far[0] = 0.2675 |
| §12.1 | off-centre contrast s0 | 0.08 | /xoff_s0/contrast_near_minus_far[0] = 0.0833 |
| §12.1 | off-centre contrast s1 | 0.05 | /xoff_s1/contrast_near_minus_far[0] = 0.04839 |
| §12.1 | off-centre contrast s2 | -0.06 | /xoff_s2/contrast_near_minus_far[0] = -0.05779 |
| §12.1 | matched contrast trained s0 | 0.10 | /trained_s0/contrast_matched_on_band_axis_wall_dist[0] = 0.1001 |
| §12.1 | matched contrast trained s1 | 0.07 | /trained_s1/contrast_matched_on_band_axis_wall_dist[0] = 0.0725 |
| §12.1 | matched contrast trained s2 | -0.04 | /trained_s2/contrast_matched_on_band_axis_wall_dist[0] = -0.04445 |
| §14 | replica G1 s0 | 0.90-0.95 | /replica_s0/g1_median[0] = 0.949 |
| §14 | replica G1 s1 | 0.90-0.95 | /replica_s1/g1_median[0] = 0.9493 |
| §14 | replica G1 s2 | 0.90-0.95 | /replica_s2/g1_median[0] = 0.9049 |
| §14 | replica contrast s0 | 0.34-0.48 | /replica_s0/contrast_near_minus_far[0] = 0.473 |
| §14 | replica contrast s1 | 0.34-0.48 | /replica_s1/contrast_near_minus_far[0] = 0.3413 |
| §14 | replica contrast s2 | 0.34-0.48 | /replica_s2/contrast_near_minus_far[0] = 0.4819 |
| §12.1 | replica matched s0 | 0.10-0.27 | /replica_s0/contrast_matched...[0] = 0.2635 |
| §12.1 | replica matched s1 | 0.10-0.27 | /replica_s1/contrast_matched...[0] = 0.1029 |
| §12.1 | replica matched s2 | 0.10-0.27 | /replica_s2/contrast_matched...[0] = 0.2658 |
| §12.2 | same-pipeline AR(1) high band min | 0.52 | v6_frequency.json:min band_high over 10 models = 0.5182 |
| §12.2 | ... max | 2.82 | max = 2.823 |
| §12.2 | phase at w=3, 4 smallest |.| | -0.44..-0.04 | sorted phases = -0.4418 |
| §12.2 | white-noise high band | 0.81 | /white_s0/band_high[0] = 0.8137 |
| §13.3 | regret model | see text | v6_shapley_dyn.json:/pooled/model[0] = 0.0496 |
| §13.3 | regret dyn_point | see text | v6_shapley_dyn.json:/pooled/dyn_point[0] = 0.05329 |
| §13.3 | regret dyn_prior_avg | see text | v6_shapley_dyn.json:/pooled/dyn_prior_avg[0] = 0.05617 |
| §13.3 | regret dyn_bayes_mean | see text | v6_shapley_dyn.json:/pooled/dyn_bayes_mean[0] = 0.0389 |
| §13.3 | regret dyn_true_mu | see text | v6_shapley_dyn.json:/pooled/dyn_true_mu[0] = 0.03794 |
| §11.2 | use term 10-fold clear p_x | 0.03 | v6_observer_use.json:/clear/mean[use_10fold][0] = 0.02889 |
| §11.2 | ... p_y | 0.05 | [1] = 0.04504 |
| §11.2 | use 10-fold first-visible p_x | 3.4 | /first_visible/mean[4][0] = 3.358 |
| §11.2 | ... p_y | 0.13 | [4][1] = 0.132 |
| §11.1 | planted spiral pair_lin | 0.105 | v6_observer_plant.json:/pair_lin/mean = 0.1046 |
| §11.1 | planted spiral pair_knn | 1.000 | v6_observer_plant.json:/pair_knn/mean = 1 |
| §11.1 | planted spiral aug_lin | 0.230 | v6_observer_plant.json:/aug_lin/mean = 0.2301 |
| §11.1 | planted spiral aug_knn | 0.276 | v6_observer_plant.json:/aug_knn/mean = 0.2759 |
| §11.1 | nonlinear head head_r2 | 0.821 | v6_observer_auxnl.json:/head_r2/mean = 0.8212 |
| §11.1 | nonlinear head lin | 0.805 | v6_observer_auxnl.json:/lin/mean = 0.8053 |
| §11.1 | nonlinear head knn | 0.638 | v6_observer_auxnl.json:/knn/mean = 0.6378 |
| §11.1 | nonlinear head twin_lin | 0.045 | v6_observer_auxnl.json:/twin_lin/mean = 0.04506 |
| §11.1 | causal flag rows kept | 31105 | v6_observer_causal.json:/rows_kept = 3.11e+04 |
| §11.1 | causal S_mu | 0.127 | /mean[1][4] = 0.1271 |
| §11.1 | causal ceiling | 0.986 | /mean[0][4] = 0.9863 |
| §11.1 | causal max identity residual | 0.004 | /max_abs_identity_residual = 0.004196 |


Interval values in the text (e.g. off-centre contrasts [-0.04,0.21], [-0.10,0.19], [-0.19,0.07]; causal S_mu [0.107,0.145];
use term CIs; Shapley pooled CIs [0.051,0.062], [0.035,0.043]; spiral [0.203,0.253], [0.256,0.292]; nonlinear head
[0.784,0.833]; frequency phase lead +0.25 [0.20,0.32], +0.09 from novel_system_parts/frequency.json across_seeds) were read
from the same files by hand and re-checked. Decision-Jacobian finite-difference ratios (0.35 [0.31,0.38], 0.20 [0.12,0.27];
position 1.03 / 0.73) are from novel_counterfactual.json /decision_jacobian/across/fd_1e-2. Monitor numbers at budget 0.02
(0.087-0.098 vs 0.072-0.079) from novel_counterfactual_parts/monitor_s*.json.

Removed in v6 (no longer printed): "two frictions"; "the occluder causes a position-dependent push gain"; the Spearman
"-0.89---0.79"; "prediction is confirmed where the input power rose"; "efficiency to 1e-16" as evidence; abduction
"rung-3" label; decision-Jacobian position ratios as a finding.
