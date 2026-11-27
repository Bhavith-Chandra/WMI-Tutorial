# New Part: "New Methods for World-Model Interpretability" — build spec

Source notes (read the relevant one fully): /home/claude/research_notes/WMI new methods/
- belief_filtering.md (track 2), control_sysid.md (track 1), symmetry_physics_causal.md (track 3), decision_planning.md (track 4)
Pilot code: experiments/code/belief_*.py, track3_*.py; research_notes/.../control_sysid_pilots/; experiments/new_methods_dp/

## Organising idea (the Part's thesis)
LLM interpretability has no ground truth for what a representation *should* be. A world model does: the world it models is a dynamical system with actions, an ideal (Bayes) observer, conserved quantities, counterfactuals, and a planner whose regret is measurable. Every method in this Part compares the model to one of those **references**:
- Ch N1 "The ideal observer" — compare belief to the Bayes filter (Group A)
- Ch N2 "The imagined system" — identify the system the model imagines, in coordinate-free input–output terms (Group B)
- Ch N3 "Counterfactuals and the planner" — rung-3 abduction, action-explained surprise, regret attribution (Group C)

## Admission rule (non-negotiable; user: "only the ones we can confidently verify")
A method enters the main text only if ALL hold:
1. Formal definition + stated theorem/proposition with full proof (LaTeX, goes to appendix if long).
2. Exact verification on the spring-ball linear-Gaussian oracle (closed form; numbers match theory to stated tolerance).
3. Planted POSITIVE control (a model built to have the property is detected, with recovered magnitude) and NEGATIVE control (untrained twin / null / shuffled) — both pass.
4. PushBall result on 3 seeds with bootstrap intervals (over episodes, and across seeds).
5. Tested code in the package with pytest (oracle tests assert theory values).
Methods failing any item go to a short honest "What did not work" section (with the failure numbers), not the main text.

## Engineering contract (avoid collisions)
- Code: /home/claude/paper_v4/code/wmi_audit/novel/<group>_*.py ; tests: /home/claude/paper_v4/code/tests/test_novel_<group>.py. Do not edit other package files (experiments agent owns them); import from them if useful.
- Scripts: /home/claude/experiments/novel/<group>/ ; outputs: /home/claude/experiments/out/novel_<group>.json (+ csv). NEVER write to results.json (other agents write it).
- LaTeX: /home/claude/paper_v4/sections_new/novel_<group>.tex (one chapter, \chapter-level per the paper's class — check main.tex for whether it uses \section), proofs in sections_new/novel_<group>_proofs.tex, figures in figures/novel_<group>_*.pdf using paper_v4/tools/style.py (Computer Modern, paper colours). Bib entries to add: sections_new/novel_<group>.bib (verified only).
- Do NOT edit sections/, main.tex, references.bib — the writer integrates.
- Existing models: do not modify. New small models (CPU, <20 min each) allowed for controls.

## Writing contract
Traditional tutorial prose (Burges/LeCun style): NO boxes/callouts. For each method: motivating question in plain words → example → definition → proposition → algorithm (algorithm2e) → oracle check → controls → PushBall result (headline number + one-sentence lesson; detail to a table) → limits & cost (needs simulator? labels? retraining?) → nearest prior work and what is new. Numbers only from your JSON outputs. Claims scaled to toy evidence.
