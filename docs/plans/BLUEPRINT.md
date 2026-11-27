# Blueprint for v4: "World Model Interpretability: A Practical Guide"

This is the design brief for a full rewrite. It sets the thesis, the framework, the table of contents, the new techniques, the validation standard and the voice. The case studies (Case A recurrent model, Case B transformer) are kept as they are in /home/claude/paper_v3 (content and numbers); everything else is rebuilt.

## 1. The thesis (our own view)

A world model is not a feature extractor. It is a **belief about how the world works that an agent acts on**. Interpreting it is therefore not mainly "what does this neuron mean?" but:

> **What world does this model believe in, where does that world differ from ours, and do the differences change what the agent does?**

Three consequences drive the whole guide:

1. **The object of interpretation is the imagined world**, not a single activation. A world model can be queried like a simulator: you can set its state, push its actions, and watch what it imagines. So we can study the world it believes in directly, with the tools science uses on real systems: measurement, intervention, system identification, symmetry tests.
2. **Every claim must be triangulated.** One line of evidence is never enough. A claim about a world model is credible only when three independent kinds of evidence agree:
   - **Representation** (what can be read from the state),
   - **Intervention** (what changes when you change the state or the action),
   - **Behaviour** (what the imagined world does, checked against the real one or against laws it must obey).
   Agreement between them is the guide's standard of validity. Disagreement is a finding.
3. **What matters is decided by decisions.** A world model does not need to be right about everything, only about what its decisions depend on. Interpretation should be weighted by stakes.

## 2. The framework: five audit targets (State, Law, Lever, Stake, Trust)

| Target | Question | What it covers |
|---|---|---|
| **State** | What does the model believe is true right now? | representations, filtering vs imagination, what is readable from encoded vs imagined states |
| **Law** | How does the model believe the world evolves on its own? | imagined physics, rollout faithfulness, error growth, conservation and symmetry, latent causal structure |
| **Lever** | What does the model believe its actions do? | action effects, controllability, exogenous vs endogenous parts of the state, action counterfactuals, action-ignoring |
| **Stake** | Which of these beliefs matter for the agent's decisions? | decision relevance, decision-weighted error, model exploitation, winner's curse, planner-induced distribution shift |
| **Trust** | Does the model know when its beliefs are wrong, and can that be fooled? | uncertainty, surprise, monitors and their evasion, generalization and shift, guarantees |

Mapping to the user's earlier three pillars: State = representational fidelity; Law + Lever = dynamical and causal validity; Stake = decision relevance; Trust is added because deployment needs it.

Evidence ladder (used throughout, plain words): *readable* → *used* → *carried forward in imagination* → *holds where it matters* → *survives an adversary*.

## 3. New, world-model-native techniques (the guide's centre of gravity)

LLM tools (probes, patching, sparse dictionaries) appear, but as supporting tools inside this framework, with their world-model-specific failure modes. The new or newly framed techniques, each with: intuition, definition, recipe (algorithm), what it can and cannot show, triangulation partner, demo (closed-form spring-ball or PushBall), status (literature / adapted / proposed):

**State**
- *Filtering–imagination gap*: compare what is readable from encoded (filtered) states vs imagined states with a probe refit on each (transfer vs refit). (proposed; demo exists)
- *Surprise decomposition*: difference between the model's predicted next state and its updated state after seeing the observation, broken down by variable: which variables the model fails to anticipate. (proposed; demo needed)

**Law**
- *Imagined-physics identification (model-implied parameters)*: treat the model's imagination as an unknown physical system and fit an interpretable law to it (e.g., friction, restitution at walls, gravity); compare the model-implied parameters with the true ones. A "belief diff". (adapted from GAUGE-style video fitting and symbolic distillation; proposed as a general audit; demo needed)
- *Metamorphic tests in imagination*: relations the true world obeys and the imagined world must too: mirror symmetry, translation invariance, action-null (no push, no agent-driven motion), conservation where applicable, composition (k steps at once vs one step k times). Run in latent/decoded rollouts, not pixels. (adapted from software metamorphic testing; demo needed)
- *Rollout faithfulness and error growth*: Proposition with proof; certified horizon. (existing)
- *Latent causal graph from interventions*: edit one readable variable, measure which readable variables change at the next imagined step; compare the graph with the true one. (proposed; demo needed)
- *Dynamics analysis* (Jacobians, growth rates) as an optional deeper tool. (existing)

**Lever**
- *Action-effect maps and action counterfactuals*: same state, different actions; does imagination differ as the world would? Action-ignoring score. (existing demos)
- *Controllability analysis*: from the action Jacobians along a rollout, compute which readable directions the model believes actions can move (controllability Gramian, classical control theory) and compare with the true system; separates exogenous from endogenous state. (proposed; demo needed)

**Stake**
- *Decision relevance by intervention*: edit a variable, check whether the plan changes, and whether it changes as it would in the real world. (existing demo)
- *Decision-weighted error*: model error weighted by how much the decision depends on it; why average error misleads. (literature: DRPE, plan-cost gap; proposition existing)
- *Exploitation audit*: exploitability gap, winner's curse vs error-seeking. (existing demo; fix 0.046 vs 0.056 definitional inconsistency: define once, report consistently)

**Trust**
- *Monitors and their evasion*: surprise-based monitors, stealth attacks that lower the model's own error. (existing demo)
- *Shift and generalization*: pre-registered held-out regimes. (existing demo)
- *Guarantees relative to a world model*: the tube argument. (existing proposition)

**Causal verification across rollouts (cross-cutting chapter)**: interventions, interchange (with an implementable recipe: objective, subspace dimension choice, code sketch), rollout interchange accuracy and abstraction horizon. (existing)

**Auditing without a simulator** (industry reality, new chapter): what to do when there is no ground-truth simulator: metamorphic tests, self-consistency (composition, cross-seed and cross-model agreement), paired real-world interventions and natural experiments, partial ground truth (a few labelled variables), decision-level outcome checks. Be explicit about what each can and cannot establish.

## 4. Table of contents (new)

Front matter: title, abstract (audience, what you will learn, why now), "How to read this guide" (three reading paths: researcher, practitioner/auditor, newcomer).

**Part I. Foundations**
1. Why world models need their own interpretability (the problem in three stories; the thesis; how this differs from LLM interpretability: compact table; who this is for; what you will be able to do after reading)
2. World models in one picture (the tuple; encoded vs imagined; five families in one table; two running examples: the spring-ball (linear-Gaussian, solved exactly) and PushBall)
3. What it means to understand a world model (State, Law, Lever, Stake, Trust; the evidence ladder; triangulation; sources of ground truth: simulator, real interventions, laws and symmetries)

**Part II. The toolkit**
4. State: what the model believes now
5. Law: how the model believes the world evolves
6. Lever: what the model believes its actions do
7. Intervening in imagination: causal verification across rollouts
8. Stake: which beliefs matter for decisions
9. Trust: knowing when the model is wrong

**Part III. Practice**
10. Two worked case studies (kept from v3)
11. Auditing without a simulator
12. The audit playbook (end-to-end protocol with decision points; reporting card; which tool for which family; tools and libraries)
13. A field guide to pitfalls

**Part IV. Outlook**
14. Open problems and a research agenda
15. Key takeaways
Annotated reading list (15–20, grouped). References. Appendices (proofs; experimental details and intervals; notation; code sketches).

Target 50–58 pages, 60–80 references, ~20 figures.

## 5. Validation and triangulation standard

- Every empirical claim about our models: from experiment outputs only (results.json, CSVs), intervals in the appendix.
- Every new technique: demonstrated on spring-ball (closed form) or PushBall, with its triangulation partner, before it is recommended. If a demo is not available, mark the technique "proposed, not yet demonstrated" and keep it short.
- Every literature claim that carries an argument: at least one peer-reviewed or primary-read source; never rest on a summary-only read; no reference notes printing in the PDF (move incomplete-reference tracking to REFERENCE_TODO.md only).
- Each chapter ends with a short "Triangulation check" box: which representation, intervention and behaviour evidence support its main claim.

## 6. Voice

Human, friendly, direct. Plain words first, then the formal statement. Short paragraphs. Second person where it helps ("you can ask the model…"). One concrete example before every definition. Strong, independent opinions stated plainly and argued ("we think…, because…"), separated from evidence. No jargon before it is explained; a two-page primer of the borrowed LLM-interpretability vocabulary in Chapter 1 or 2. Figures that teach, captions that say what to notice.

## 7. What to fix from the reviews of v3

From REVIEW_LEARNER.md (6/10) and REVIEW_EXPERT.md (when available): jargon before definitions; no own-model protocol (stochastic latents, pixels, thresholds, no simulator); DAS not implementable; Section-order problems; numbers before the case study and repeated; Def. 2 too abstract (drop the heavy abstraction-defect apparatus; keep the idea in plain words: "compare with the right baseline"); prerequisites (Riccati etc.) explained or moved; Pillar III ambiguities and the exploitability-gap inconsistency; notation errors; survey-like sections; missing code link (placeholder); reference notes printing; length.
