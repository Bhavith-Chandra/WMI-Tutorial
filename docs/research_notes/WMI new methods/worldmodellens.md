# WorldModelLens: full study (repo + paper)

Repo studied: `/home/claude/bhavith-chandra/worldmodellens`. This is a shallow clone with a single commit (HEAD "Merge pull request #80 from Bhavith-Chandra/cleanup-scratch", 2026-11-12). Remote: github.com/Bhavith-Chandra/worldmodellens. The README links github.com/Bhavith-Chandra/WorldModelLens, which is the same repo since GitHub paths are case-insensitive. Package `world_model_lens` v0.2.0 (pyproject name `world_model_lens`, PyPI badge `world-model-lens`; the PyPI page could not be fetched, so the release state is unverified). License: MIT, "Copyright (c) 2024 World Model Lens Team". **The string "Elemental" appears nowhere in the repo**. If the guide credits Elemental Research Group, that comes from our notes, not from the repo or paper. I did not modify the repo. Tests ran on a copy at /tmp/wml_env/src_copy.

Paper: arXiv **2606.09936v1** [cs.LG], 7 Jun 2026. "One Lens, Many Worlds: A Capability-Typed Interface for World-Model Interpretability". Verified on alphaXiv (primary PDF pages 1–10, 12–13). Authors: Bhavith Chandra Challagundla (NYU), Sanskar Pandey, Param Thakkar (VJTI), Rishikesh Mallagundla (Mercity), Yugandhar Reddy Gogireddy (USC), Wenhao Lu, Hindol Roy Choudhury, Shravani Challagundla, Mohamed Deraz Nasr (Georgia Tech), Spursh Deshpande. Several are listed as independent researchers.

## What it is
A TransformerLens-style hook-and-cache substrate for world models, in three layers:
1. **Adapter layer.** `BaseModelAdapter(ABC, nn.Module)` plus a `WorldModelCapabilities` descriptor with 7 booleans: has_decoder, has_reward_head, has_continue_head, has_actor, has_critic, uses_actions, is_rl_trained. It is normalised so that actor ⇒ uses_actions and reward ⇒ rl_trained. A `BackendRegistry` is indexed by a `WorldModelFamily` enum.
2. **Hook/cache layer.** `HookedWorldModel` provides `run_with_cache` (time-indexed `ActivationCache` keyed by (name, t); it stores tensors, lazy callables and torch.distributions; offload to host or disk, fp16, Zarr/HDF5 lazy trajectories) and `run_with_hooks` (pre/post hooks restricted to a step or time slice, with a string grammar such as `z[0:10]`, `t=5.z`, `transition.pre`). There is also a `kv_cache` hook for transformer memory, `imagine()` (prior rollouts, actor-sampled actions when present), intervention replay, and `HookedRootModule` (leaf-module hooks such as `attn.hook_pattern`).
3. **Analysis layer**, written once against the interface: probing (linear/ridge/logistic, stratified CV, permutation tests; DINO/CLIP semantic probes; cross-modal; geometry/PCA; temporal memory retention); patching (activation patching, causal tracing in the noise-and-restore style, path patching, dimension patching, greedy circuit discovery, `causal_interchange`, which swaps activations between trajectories and has no learned rotation, so it is not DAS); SAEs (ReLU/top-k/gated, trainer, evaluator with L0, reconstruction and dead fraction; SAE feature circuits); attribution (IG with 50 steps, SmoothGrad, AOPC faithfulness, temporal/sublayer attribution); CKA layer analysis; disentanglement (MIG, DCI, SAP); belief analysis (KL surprise timeline posterior‖prior, concept search, latent saliency, hallucination detection); uncertainty (ensemble, MC-dropout, epistemic/aleatoric decomposition, Mahalanobis OOD, isolation forest); branching/counterfactuals (`ImaginationBrancher`, state/action/noise/intervention counterfactuals, `AttributionAnalyzer.find_critical_points`); causal (effect estimator over dims/states/trajectories, `TrajectoryAttribution` with a temporal causal graph from ablations and a latent interaction matrix); safety (`SafetyAnalyzer.run_safety_audit`, `AdversarialAttacker` on latents/probes, `MisalignmentDetector`, model cards); and infra (CLI `wml`, optional FastAPI server, Prometheus/OpenTelemetry monitoring, benchmarks including CartPole, gridworld, continuous control, synthetic mechanistic benchmarks such as `DecisionCircuit`, and perf profiling).
Package size: ~46.9k lines of Python under `world_model_lens/`.

## Minimal interface: three conflicting statements
- README: "The only required methods are `encode()` and `dynamics()`."
- Paper §3.1: four required methods, `encode(obs, h_prev)`, `transition(h, z, action)`, `initial_state(batch, device)`, `sample_z(logits, temperature)`, plus five optional heads (decode, predict_reward, predict_continue, actor_forward, critic_forward).
- Code: only `encode` is `@abstractmethod`. `transition` raises NotImplementedError. `initial_state` and `sample_z` have defaults. `dynamics(h)` is optional and returns h by default. The docstring lists "REQUIRED: encode, transition, initial_state, sample_z, named_parameters, to, eval, train".
For the guide, the paper's version is the accurate description: encode + transition + initial_state + sample_z, with optional heads gated by capabilities.

## Backends (files in `world_model_lens/backends/`)
DreamerV1, V2, V3, PlaNet, RSSM (generic), TD-MPC2, IRIS, Decision Transformer, transformer world model, Ha–Schmidhuber, I-JEPA, V-JEPA, contrastive predictive, diffusion, video world model / video adapter, toy video, toy scientific, planning adapter, robotics, autonomous driving, generic, and a custom template. Paper Table 1 lists 9 families: DreamerV1–3, PlaNet, TD-MPC2, IRIS, DT, I-JEPA, Ha–Schmidhuber.
- Only the I-JEPA and V-JEPA adapters contain checkpoint-loading code (`load_state_dict`). The paper's limitations section says some adapters are "faithful re-implementations" rather than loaders of released weights. The deep demo is I-JEPA only (Spearman IG-vs-attention ≈0 in 3 of 4 predictor layers). Overheads are +12.3% with hooks mounted and inactive and 6.7× with a full cache, and are marked "to be finalized".

## Test run (done)
Venv with `--system-site-packages` (Python 3.13, torch 2.15 from system), `pip install -e` of a copy, then `pytest tests` → **333 passed, 1 skipped, 3 deselected (network-marked) in 11.2 s**.

## Problems found (checked by running unless stated)
1. **Continuous latents get one-hot sampled.** The base `sample_z` applies Gumbel-argmax to the last dimension unconditionally. A 3×5 Gaussian input returned one-hot rows (run). The paper says identity for continuous latents. PlaNet and DreamerV1 (continuous RSSMs) do not override it. **`PlaNetAdapter.imagine(...)` crashes** with "input has inconsistent input_size: got 34 expected 18" (run), because the base `dynamics()` returns h and `sample_z` one-hots it into a d_h-sized z. `HookedWorldModel.imagine` calls the same adapter `dynamics`/`sample_z` path (code read, not run for PlaNet).
2. **Capability descriptors do not match paper Table 1.** DreamerV1, DreamerV2, PlaNet, Ha–Schmidhuber and Decision Transformer adapters never set capabilities, so all 7 flags are False (grep; PlaNet instance printed all-False). IRIS declares reward only (Table 1: decode, reward, continue). DreamerV3 and TD-MPC2 set the full RL set. Analyses that "dispatch on H(c)" will silently skip heads for these families.
3. **Examples are stale.** 11 of 11 tried examples fail with the current API (01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 12): DreamerV3 encoder shape mismatch (192×64 vs 3×32) or "too many values to unpack". `run_with_cache` now returns a 3-tuple (WorldTrajectory, LatentTrajectory, ActivationCache), while the README shows 2. README snippets also call `analyzer.ood_detection` and `hallucination_detection`, which do not exist on `BeliefAnalyzer` (the methods are `detect_hallucinations` etc.).
4. **No planner abstraction.** `envs/gymnasium_hooks.py::plan` is random shooting that reads `self._current_state` but calls `wm.imagine(start_state=None, ...)` (code read, not run). It ignores the current belief and would fail on `start_state.state`. `PlanningAdapter` is a toy network that outputs actions. TD-MPC2 has no MPPI. There is no CEM/MPPI, no candidate-set evaluation and no simulator-in-the-loop comparison.
5. **The safety audit is heuristic.** "OOD" means a state's mean-absolute deviation exceeds mean+2sd *within the same trajectory*. "Dynamics instability" means mean |Δstate| > 5.0 (a fixed constant). It is not calibrated and not attacked.

## Which techniques from our guide it supports or could host
| Guide technique | WorldModelLens status |
|---|---|
| Probes with controls (State) | Probes + CV + permutation tests: **yes**. Untrained-twin/hashed-input controls: script it yourself (Hewitt control tasks are cited, not built in) |
| Filtering–imagination gap (transfer vs refit) | **Hostable**: posterior via run_with_cache, prior via imagine; transfer/refit must be scripted (blocked for continuous-latent backends by bug 1) |
| Surprise decomposition | Scalar KL surprise timeline: **yes**. Per-variable decomposition: no |
| Imagined-physics ID / belief diff, metamorphic tests | No. `PhysicsHallucinationDetector` lets you add constraints, the nearest hook |
| Rollout faithfulness / error growth / certified horizon | Partial (reconstruction/consistency hallucination detectors). No simulator-referenced error-growth tool. A gymnasium env adapter exists |
| Latent causal graph | Partial: `TrajectoryAttribution` builds graphs over latent *dimensions* from ablations, not over readable variables |
| Jacobians / Lyapunov / controllability Gramian | No |
| Action counterfactuals / action-ignoring score | Action counterfactuals: **yes** (`generate_action_counterfactual`). Score: no |
| Interventions / interchange / DAS | Patching, causal tracing, activation interchange: **yes**. Learned-rotation DAS: no |
| Decision relevance, decision-weighted error, exploitation audit (Stake) | **No** (no planner, no candidate set, no world reference) |
| Monitors and evasion | OOD/uncertainty/hallucination monitors: **yes**. Adversarial latents vs probes: yes. Monitor-aware adaptive attacks: no |
| Shift, conformal tubes, guarantees | No |
| SAEs / CKA / attribution | **Yes** |

**Track-4 methods (decision_planning.md) it could host.** All four shortlisted methods need two things it lacks: (a) a `Planner` object (candidate set, smoothed weights, temperature, chosen plan) that `HookedWorldModel` can run, cache and hook, and (b) a world-side reference (simulator with a state interface, or a differentiable simulator). With those, M3 (decision Jacobian) is one autograd call through `imagine` plus the probe lift. M2 (Shapley regret) is 2^|players| planner calls with `run_with_hooks` edits. M4 (contrastive plan attribution) reuses its IG code on action sequences. M1 needs the simulator Q-Hessian. Suggested additions: `world_model_lens.planning` (CEM/MPPI with exposed elites/weights, a decision-Jacobian helper, a regret/Shapley helper) and a `SimulatorReference` protocol. Fixing bug 1 is a prerequisite for any imagination-based audit on continuous-latent families.

## Correct BibTeX
Paper (preferred; verified on arXiv/alphaXiv):
```bibtex
@misc{challagundla2026onelens,
  title         = {One Lens, Many Worlds: A Capability-Typed Interface for World-Model Interpretability},
  author        = {Challagundla, Bhavith Chandra and Pandey, Sanskar and Thakkar, Param and Mallagundla, Rishikesh and Gogireddy, Yugandhar Reddy and Lu, Wenhao and Roy Choudhury, Hindol and Challagundla, Shravani and Nasr, Mohamed Deraz and Deshpande, Spursh},
  year          = {2026},
  eprint        = {2606.09936},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  note          = {WorldModelLens, software at https://github.com/Bhavith-Chandra/WorldModelLens}
}
```
Software entry as given in the repo README (single author; keep only if citing the code separately):
```bibtex
@software{worldmodellens,
  title  = {World Model Lens: Interpretability for World Models},
  author = {Bhavith Chandra Challagundla},
  year   = {2026},
  url    = {https://github.com/Bhavith-Chandra/WorldModelLens}
}
```
Uncertain: the surname split "Roy Choudhury" (as printed: "Hindol Roy Choudhury") and "Nasr" for "Mohamed Deraz Nasr". Confirm with the authors.

## Other in-repo documents
`docs/whitepaper_pvl.md`, `whitepaper_aaf.md` and `whitepaper_pvl_aaf.md` ("WorldModelLens Research Team"; I-JEPA ViT-H/14: probe-gradient steering "+420%", 40.4% ranking inversions in predictor layer 0). These are companion drafts, not the arXiv paper. Their claims were not checked.
