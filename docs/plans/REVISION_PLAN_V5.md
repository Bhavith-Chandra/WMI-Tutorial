# v5 revision plan (adjudicated from REVIEW_V4_NEWCOMER / _EXPERT / _PRACTITIONER)

Goal: the reference guide academics + industry hand to their teams. Readable, triangulated, every number traced, every code sketch tested.
Page target: ≤60 total (body ≈50). New practitioner material is paid for by moving proofs/derivations to appendix and cutting number walls.

## A. Science corrections (must, owner: writer, numbers from experiments agent)
1. Calibration (§4.3, §10 Step 2, Fig 16b): NOT a pure offset. Report: corr 0.91→0.70 encoded→imagined; offset-only fix R² 0.22, slope+offset 0.48, refit 0.82 → "velocity is rotated and scattered in imagination, not just shifted". Recompute in tools/calib.py and use script output.
2. Friction behaviour (T1): drop "one fixed friction"/"does not follow at all". Correct claim: imagined friction tracks truth weakly — pooled slope 0.44 [0.35,0.52], r 0.24 [0.19,0.30]; within held-in range r≈0.06; no-push mean moves 1.01→1.86. Message: "strongly compressed, biased toward ~1".
3. 14% under-response explanation: remove unless the logged-push confound experiment (B2) supports it. Flag no-push probe as off-distribution (40 zero-force steps vs training 4–16).
4. Triangulation: (a) one table in §3.3 mapping each technique to exactly ONE corner, enforced everywhere (causal graph = intervention; action Jacobian = intervention; Gramian = intervention on the model's local linearisation → call it "Law/Lever, intervention"; belief diff = behaviour; probes = representation). (b) Admit shared readouts/episodes ⇒ corners are not fully independent; say what independence is achieved and what isn't. (c) Positive control (B1): a planted model that DOES use friction must light up all three corners — otherwise agreement on a null is weak.
5. Invariance §4.2: ridge probes are not invariant to non-orthogonal reparam; whiten (and actually do it in code); Gramian is metric-invariant in its rank/ratios — fix the listing.
6. Mirror metamorphic: 0.0382 vs threshold 0.038 with straddling interval → "borderline, not a violation under our declared rule". Keep composition as the clear violation.
7. Case A planner: data show mild error-seeking (percentile 0.57 [0.54,0.60]; error at chosen plans 0.052 vs 0.046). Rewrite "mostly winner's curse" → "mild error-seeking plus selection optimism; the percentile diagnostic alone can't separate them — here's the test that does". Fig 15 then becomes apt.
8. Citation misreadings (expert §8): fix all five. Add missing refs: Nanda 2023 Othello linear, Jenner 2024, Taufeeque 2024, Garrido 2025 V-JEPA intuitive physics, Rubenstein 2017 / Beckers&Halpern 2019, PETS, MBPO, Gao 2023 overoptimisation, empirical Gramian (Lall et al. 2002). DreamerV3 → Nature 2025. Verify each via web/alphaXiv; no unverified bib entries.
9. Overclaims: abstract "every tool derived first in linear-Gaussian" → only those that are; drop "no counterpart in LLM interp"; label surprise decomposition = adaptation of Kalman innovation diagnostics, causal graph = adaptation of interventional discovery; new = their use on imagined vs encoded states + the audit protocol.
10. Smaller errata (expert table): fix all 27 items incl. Fig 5b caption, 1.5×/2.0×, 45° k range, Gramian rank at K=1, friction controllability null control (B3), untrained-net-actions claim, TV convention, "0.027 within 0.024" → above, ψ/ρ/G/P/σ/K/h symbol collisions, Eq. 10 abs vs squared shares (95% claim).
11. State verdict split: "learned beyond controls" vs "available to planner" (occluded u: margin 0.009 vs controls but 0.99 of oracle).
12. Rename results.json key exploitability_gap→selection_optimism (keep alias note in README).
13. Say which probe each friction R² is (0.165 visible regime / 0.156 all steps / 0.13 surprise probe).

## B. New experiments / code (owner: experiments agent) — no retraining of existing models; small new models OK
B1. Planted positive control: train PushBall variant(s) that must use friction (e.g. velocity observed + friction-informative pushes, or friction as input channel). Run probe / decision-relevance+graph / belief-diff → all three corners must go positive. 3 seeds.
B2. Logged-push confound: estimate friction from imagination with pushes logged in-distribution (spans 4–16) vs no-push; test whether 14% action under-response explains bias.
B3. Null for friction controllability 0.016: untrained twin + shuffled-action control.
B4. Calibration residual reanalysis (all 3 seeds, full test set).
B5. Ω with averaging over candidate plans (practitioner): report interval improvement.
B6. Reference package `paper_v4/code/wmi_audit/`: probes (episode-split CV, shuffled-label + untrained-twin controls), joint edit (per-sample random norm, whitening, support filter), DAS (fixed indexing), belief diff (1-D pooled fit, correct masks), controllability Gramian (vmap(jacrev)), metamorphic tests, surprise decomposition, cross-seed disagreement, Ω. pytest suite using spring-ball linear-Gaussian model as oracle (known answers) + PushBall smoke tests. Appendix D sketches must be excerpts of tested code.
B7. Cost/time/data table: measure wall-clock (CPU) and data needs per technique; mark simulator / labels / real executions required.

## C. Practitioner material (owner: writer)
C1. Cost, data and requirements table (from B7), incl. "needs simulator?" column; state plainly DAS, matched edits, decision-relevance, exploitation audit need a simulator or real executions.
C2. Fallback when ≥3 seeds / untrained twin infeasible (checkpoints along training, dropout/ensemble heads, bootstrap over episodes) and its effect on Ch. 11.
C3. Safety-case audit card: config ID, ODD, hazard trace, threshold rationale, n and intervals per cell, claim–argument–evidence, residual risk, independence of auditor.
C4. One-page standards mapping: UL 4600, ISO 21448 (SOTIF), ISO/PAS 8800 (note: excludes AI elements developed outside vehicle), EU AI Act (Digital Omnibus timing — verify), WM as on-board component vs verification tool. Verify every standards fact by web; no SR 26-2 unless verified.
C5. Thresholds: derive from planner sensitivity / hazard severity; define "≈0", "edges recovered". Monitors: detection rate at fixed false-alarm rate, plus AUROC.
C6. Worked number for the WM-relative guarantee (Prop 9).
C7. No-simulator chapter: add driving-relevant sources (perception labels, ego odometry, log replay, driving metamorphic relations, handedness breaks mirror symmetry). Keep honest: proposed, not demonstrated, unless run.
C8. Tools: versioned table (TransformerLens, nnsight, pyvene, SAELens, torch.func, WorldModelLens, reference WM codebases, closed-loop sims); verify venues; add driving/BEV family row to families table.

## D. Readability / layout (owner: writer)
D1. Layout bugs: empty §12.5, empty App C, Table 11 past Part IV banner, Table 13 splitting code. Use \FloatBarrier / [H].
D2. Joint edit defined before first use (move to end of §4.1).
D3. Number walls → one headline number + one sentence lesson; move detail to App B. Rewrite p.41 "how transition treats perturbations" with an explicit lesson or move it.
D4. Propositions: state in words in body; formal + proofs in App A. Uniform technique-card header for every technique.
D5. Figures: Fig 11 mask diagonal, shade vs random; Fig 18 → one episode; Fig 5b/10/13/20 legend & font fixes; Fig 15 retained with corrected framing (A7).
D6. Newcomer path includes Ch 5. Define on first use: posterior/prior, Lipschitz, Mahalanobis, TV, mean-ablation, persistence, CEM, hashed controls.
D7. Cuts: §5.5 + Case A dynamics → appendix; Prop 7 + A.2 → two sentences; Prop 3 → appendix; compress §9.3/Prop 6; trim §4.5, primer, evidence ladder, triangulation boxes; merge Fig 3 into Fig 1; dedupe App B; merge Tables 2 & 10.
D8. Placeholders: keep author/affiliation/contact placeholders (author to fill). Code link → "code/ directory in the source archive". Competing interests: draft statement that WorldModelLens is developed by the author's group (author to confirm).
D9. Ch 9 "Our view" first sentence rewrite; Ch 3 view stop overstating independence; Ch 1 view argue against the variable-naming problem (Ch 14).
