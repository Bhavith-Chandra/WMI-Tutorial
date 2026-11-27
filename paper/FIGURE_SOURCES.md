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


## Figure system (revision 6, 27 Nov 2026): one style for every figure

**Style module.** `tools/style.py` (matplotlib) and `figures/wm_palette.tex` (TikZ/pgfplots) define the same system. Every figure script imports `style.py` through a path relative to the script file, so each runs from any working directory:
`tools/figs_v5/*.py` (via `_common.py`), `tools/tech_figs.py`, `tools/case_figs.py`, `experiments/novel/observer/make_figures.py`, `experiments/novel/system/make_figures.py`, `experiments/novel/counterfactual/figures.py`. The LG data tools (`tools/lg1_random.py`, `tools/lg234.py`, `tools/calib.py`) write the `.dat` files read by the pgfplots figures; their paths are also script-relative now (re-running `lg1_random.py` and `lg234.py` reproduces the committed `.dat` files byte for byte). Every TikZ figure file starts with `\input{figures/wm_palette}`; all colour and style definitions there are local to the figure.

**Regenerate everything.**
```
python3 tools/figs_v5/run_all.py; python3 tools/tech_figs.py; python3 tools/case_figs.py
python3 ../experiments/novel/observer/make_figures.py; python3 ../experiments/novel/system/make_figures.py; python3 ../experiments/novel/counterfactual/figures.py
```
Each script prints every data file it reads (`source:`) and every PDF it writes with its size in inches. No data were changed; every number is read from the files listed above.

**Fonts and sizes.** Text and math in STIX (a Times design: `font.serif = STIXGeneral`, `mathtext.fontset = stix`), matching newtxtext/newtxmath. 8 pt axis labels and panel titles, 7 pt ticks and legends; TikZ uses `\scriptsize` (8 pt) and `\wmseven` (7 pt). Each matplotlib figure is drawn at its printed width, `width(f) = f x 6.9 in` (`\textwidth` = 498.66 pt), and saved without a tight bounding box, so the PDF is exactly that wide. **The `\includegraphics` width must therefore stay as it is now** (or the figure must be regenerated at the new width):

| PDF | `\includegraphics` width | PDF width |
|---|---|---|
| `figures/v5/*.pdf` (11 figures) | `\linewidth` | 6.900 in |
| `figures/novel_*.pdf` except the two below | `\linewidth` | 6.900 in |
| `figures/novel_system_conservation.pdf` | `0.8\linewidth` | 5.520 in |
| `figures/novel_observer_gain_lag.pdf` | `0.55\linewidth` | 3.795 in |
| `figures/tech/fig_tech_T1, T4, T5, T6.pdf` | `0.8\linewidth` | 5.520 in |
| `figures/tech/fig_tech_T2.pdf` | `0.75\linewidth` | 5.175 in |
| `figures/tech/fig_tech_T3.pdf` | `0.78\linewidth` | 5.382 in |
| `figures/cases/fig_caseA_rollouts.pdf` | `0.75\linewidth` | 5.175 in |
| `figures/cases/fig_caseB_probes_heads.pdf` | `0.88\linewidth` | 6.072 in |

TikZ figures are drawn at their natural size: `fig_overview` and `fig_families` have a natural width equal to `\linewidth` (their `\resizebox` scales by 1.00 and 0.99); `fig_targets` is no longer wrapped in `\resizebox` (natural width 0.75 `\linewidth`); `fig_ladder` (scale 0.93) and `fig_interchange` (scale 0.91) keep their `\resizebox`, so their smallest text is 7.3 pt.

**Panel labels.** Every panel: bold "(a)" plus a short title, top left (`panel(ax, 'a', 'title')`; pgfplots `title={\textbf{(a)} title}`).

**Lines and axes.** Data lines 1.2 pt, markers 3.5 pt, reference lines 0.7 pt (identity, chance, "world = 1"), error bars 0.7 pt with 1.5 pt caps; error bars and bands are 95 % intervals unless the caption says otherwise (a few legacy panels show ±1 s.d.; their captions say so). Top and right spines removed, no grid. Legends frameless; a legend that must sit on data has a white frame.

### Colour legend (semantic; Okabe-Ito hues, colour-blind safe)

| Role | Colour | matplotlib name | TikZ name | Line / marker convention |
|---|---|---|---|---|
| trained world model (Case A recurrent model unless stated) | blue `#0072B2` | `MODEL` | `wmModel` | solid; imagined rollouts dashed |
| seeds of the trained model | shades of blue `#0072B2`, `#56B4E9`, `#00446B` | `SEEDS` | `wmModel`, `wmModelLight`, `wmModelDark` | markers o, s, triangle for seeds 0, 1, 2 |
| second / third quantity of the same model in one panel | dark blue, light blue | `MODEL_DARK`, `MODEL_LIGHT` | | |
| true world, simulator, oracle, exact theory | near-black `#1A1A1A` (second reference dark grey `#5C5C5C`) | `WORLD`, `WORLD_MID` | `wmWorld`, `wmWorldMid` | reference values as black dashed lines |
| untrained twin and other null controls | grey `#8C8C8C` | `TWIN` | `wmTwin` | dotted lines, triangle markers |
| ideal (Bayes) observer, Kalman filter | green `#009E73` | `BAYES` | `wmBayes` | diamonds, dashed ceiling lines |
| planted positive control | orange `#E69F00` (dark `#A86F00`, light `#F3C665`) | `PLANTED` | `wmPlanted` | |
| random / shuffled controls, input baselines | light grey `#BDBDBD` | `RANDOM` | `wmRandom` | always hatched (bars) or dashed (lines) |
| another trained model: transformer (Case B), retrained variants (white-noise, span-40) | reddish purple `#CC79A7` | `ALT` | `wmAlt` | |
| stress condition: held-out friction, shifted force, attack damage, failures, wall contact | vermillion `#D55E00` | `SHIFT` | `wmShift` | |
| one model's five state variables (only where they are the series) | p_x black, p_y grey, q_x purple `#AA3377`, q_y pink `#EE6677`, mu olive `#999933` | `VAR` | | |
| a parameter ramp of true systems (e.g. three frictions) | light to dark grey | `RAMP` | | |
| the five audit targets (schematic diagrams, Figs. 1-2 only) | State blue, Law vermillion, Lever orange, Stake purple, Trust green | | `tgtState` ... `tgtTrust` | categorical, diagrams only |

Rules: never a raw colour for a role; a role keeps its colour in every figure; held-out or shifted conditions of the same model are shown in vermillion or with open markers/hatching; random controls are never drawn as solid light grey without hatching or dashes.

### Figures changed in revision 6
All data figures (Figs. 5, 6, 9-18, 21-50 in the current numbering) were regenerated from the same data with this style. Content changes: Fig. 1 redrawn as a conceptual map (no pipeline strip, no technique table); Fig. 3 redrawn in two rows at print size; Fig. 17 panel (c) split into (c) correlation and (d) ratio; Fig. 25 drawn as a dot plot (variables down the page) so that it no longer looks like the probe bar chart of Fig. 39; Fig. 29b drawn as a hexbin density with per-seed medians and interquartile ranges; Fig. 32b drawn as 1 - Psi on a log axis (no symmetric-log axis; the planted true-friction control, 1 - Psi = 0 exactly, is labelled instead of hidden); Fig. 36c drawn as horizontal bars with category names; Fig. 37a drawn as a table-like dot plot with every value printed; Fig. 50 groups techniques by evidence corner instead of colouring them.
