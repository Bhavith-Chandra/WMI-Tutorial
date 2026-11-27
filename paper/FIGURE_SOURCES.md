# Figure provenance (revision 5, design pass)

Figure numbers are those of the current build (`latexmk -pdf main.tex`, `\includenewpartfalse`, 73 pages, 35 figures).
New data figures are produced by `tools/figs_v5/fig_*.py` (run all with `python3 tools/figs_v5/run_all.py`);
each script prints every file it reads. Output: `figures/v5/*.pdf` (vector, STIX/Times fonts, at least 7 pt at print size).
No number in any figure was typed by hand; all are read from the files listed.

Paths: `EXP` = `/home/claude/experiments/out`, `AUD` = `/home/claude/paper_v4/code/wmi_audit/out`.

## New figures (14)

| Fig. | Label | Section | Kind | Script / source | Data read |
|---|---|---|---|---|---|
| 1 | `fig:overview` | 1.3 Contributions | TikZ diagram | `figures/fig_overview.tex` | none (map of the guide; technique-to-corner assignment follows Table 3 `tab:corners`) |
| 3 | `fig:families` | 2.2 Families | TikZ, **adapted** | `figures/fig_families.tex` | none; redrawn after Hafner et al. 2019 (PlaNet, Fig. 2c), Schrittwieser et al. 2020 (MuZero, Fig. 1), Micheli et al. 2023 (IRIS), Assran et al. 2025 (V-JEPA 2), Alonso et al. 2024 (DIAMOND); all cited in the caption, all bib keys already in `references.bib` |
| 5 | `fig:pushball-data` | 2.4 PushBall | data | `fig_pushball_data.py` | `EXP/data.npz` (test split episodes 22, 25, 26; friction of train/test/held-out splits) |
| 6 | `fig:training` | 2.4 The model | data | `fig_training.py` | `EXP/train_log_{0,1,2}.csv`, `EXP/tfm_train_log_{0,1,2}.csv`, `EXP/caseB_summary.csv` (one_step_rmse/*) |
| 7 | `fig:ladder` | 3.1 Five audit targets | TikZ diagram | `figures/fig_ladder.tex` | none (the five claim strengths named in Section 3.1) |
| 17 | `fig:lever` | 6.1 Action counterfactuals (also cited in 11.1 Step 4) | data + model | `fig_lever.py` | `EXP/data.npz`, `EXP/model_trained_s0.pt` (run through `experiments/code/{common,analysis}.py`, t0 = 24, eight action-prior sequences), `EXP/caseA_seed{0,1,2}.pkl` (A2), `EXP/caseA_action_cf.csv` (transformer rows) |
| 21 | `fig:stake` | 8.4 Exploitation audit (also 11.1 Step 5) | data | `fig_stake.py` | `AUD/v5_B5_omega.csv`, `EXP/caseA_decision_relevance.csv`, `EXP/caseA_planner.csv` |
| 22 | `fig:monitor` | 9.1 Monitors (also 11.1 Step 5) | data | `fig_monitor.py` | `EXP/rev1_stealth_adv.csv` |
| 23 | `fig:guarantee` | 9.3 Guarantees | data | `fig_guarantee.py` | `AUD/v5_C6_guarantee.csv` |
| 26 | `fig:drift` | 11.1 Step 2, "How fast imagination drifts" | data | `fig_drift.py` | `EXP/rev1_bound.csv` (L_measured = 1.030 and L = 1.1), `EXP/rev3_readout_rates.csv`, `EXP/rev2_controlled_perturbation.csv` |
| 27 | `fig:edits` | 11.1 Step 3, "One step" | data | `fig_edits.py` | `EXP/rev1_edits.csv` |
| 30 | `fig:das-forest` | 11.1 Step 3, interchange | data | `fig_das_forest.py` | `EXP/rev3_das_restarts.csv` (band = mean +- 1 s.d. over 12 fits, which reproduces the [0.33, 0.44] quoted in the text) |
| 31 | `fig:planted` | 11.1 Step 6 | data | `fig_planted.py` | `AUD/v5_B1_planted.csv` (and `AUD/v5_B1_verdicts.csv`, read for consistency) |
| 35 | `fig:costs` | 13.4 What it costs | data | `fig_costs.py` | `AUD/v5_cost_table.csv` (the training row is the file's own reference value, marked "not re-measured" there) |

## Existing figures regenerated with the new style (content unchanged)

| Fig. | Label | Script | Data |
|---|---|---|---|
| 12, 14, 15, 16, 18, 34 | `fig:surprise`, `fig:physid`, `fig:metamorphic`, `fig:graph`, `fig:controllability`, `fig:nosim` | `tools/tech_figs.py` -> `figures/tech/fig_tech_T{1..6}.pdf` | `EXP/tech.pkl`, `EXP/tech_T{2..6}.csv`, `EXP/tech_springball_exact.json` |
| 28, 32 | `fig:caseA-rollouts`, `fig:caseB` | `tools/case_figs.py` -> `figures/cases/*.pdf` | `EXP/caseA_seed*.pkl`, `EXP/caseB_seed*.pkl` |

The pre-v5 versions are kept in `/tmp/oldfigs` for this session and in `/home/claude/paper_v4_bak_v5writer`.

## Unchanged figures

TikZ/pgfplots figures 2, 4, 8, 9, 10, 11, 13, 19, 20, 24, 25, 29, 33 (`figures/*.tex`, `figures/lg/*.dat`, `figures/exp*/*.dat`) are untouched; they now render in the document's Times fonts automatically.

## Adapted figures and citations

Only Figure 3 adapts prior work. Each panel is a redrawn schematic (no copied image):
(a) `hafner2019planet` (Fig. 2c), (b) `schrittwieser2020muzero` (Fig. 1), (c) `micheli2023iris`, (d) `assran2025vjepa2`, (e) `alonso2024diamond`.


## v5 integration (27 Nov 2026)
- Build now has `\includenewparttrue`: 114 pages, 38+ figures (Part III adds figures novel_observer_*, novel_system_*, novel_counterfactual_*; their data come from experiments/out/novel_{observer,system,counterfactual}.json via the scripts in experiments/novel/*/make_figures.py / figures.py). Figure numbers above are stale.
- `fig:controllability` (tech/fig_tech_T3.pdf): panel (a) now plots the reference implementation's diagonal (`results.json["v5"]["package_T1_T6"]["T3_model_diag"]`, s.d. over seeds) and annotates model 0.012 / twin 0.005 (`B3_controllability_null`); panel (b) still plots `tech_T3.csv` (earlier pipeline). Script: tools/tech_figs.py.
- `fig:physid` (fig_tech_T1) still plots tech.pkl (earlier pipeline); caption says so.
- `fig:das-forest`: band is mean ± 1 s.d. over 12 fits; the 95% CI quoted in the text is the hierarchical bootstrap from README R3.
