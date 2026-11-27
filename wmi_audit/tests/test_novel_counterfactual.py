"""Tests for Group C (counterfactuals and the planner): oracle identities on the spring-ball LQ / LG system and the
algebraic properties of the estimators. Run: pytest -q paper_v4/code/tests/test_novel_counterfactual.py"""
import itertools, math, os, sys
import numpy as np
import pytest
import torch

from wmi_audit.novel import counterfactual_core as CC, counterfactual_lq as L  # noqa: E402

@pytest.fixture(autouse=True, scope="module")
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


# ---------------------------------------------------------------- planner-visible error (LQ regret identity)
def test_lq_regret_identity_random_models():
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = dict(mu=float(np.exp(rng.normal(0, .4))), kap=float(np.exp(rng.normal(0, .4))), rho=float(np.clip(0.9 + rng.normal(0, .05), -.99, .99)))
        K = L.model_gain(p)
        assert abs(L.regret_exact(K) - L.regret_identity(K)) < 1e-10
        assert L.regret_exact(K) >= -1e-12


def test_lq_regret_identity_arbitrary_gain():
    # the identity holds for any stabilising gain, not only certainty-equivalent ones
    K = L.K0 + np.array([[0.3, -0.2, 0.7]])
    assert abs(L.regret_exact(K) - L.regret_identity(K)) < 1e-10


def test_iso_error_control():
    p_mu, p_rho = L.iso_error_pair(1.6)
    assert abs(L.one_step_mse(p_mu) - L.one_step_mse(p_rho)) < 1e-12
    assert L.regret_exact(L.model_gain(p_rho)) == pytest.approx(0.0, abs=1e-14)
    assert L.regret_exact(L.model_gain(p_mu)) > 0.01


# ---------------------------------------------------------------- Shapley
def _lq_game():
    model = dict(mu=1.6, kap=0.6, rho=0.6); P = ['mu', 'kap', 'rho']
    reg = {S: L.regret_exact(L.model_gain({k: (L.TRUE[k] if k in S else model[k]) for k in P})) for S in CC.coalitions(P)}
    return reg, P


def test_shapley_efficiency_and_dummy_lq():
    reg, P = _lq_game()
    phi = CC.shapley_regret(reg, P)
    assert abs(sum(phi.values()) - (reg[frozenset()] - reg[frozenset(P)])) < 1e-14
    assert reg[frozenset(P)] == pytest.approx(0.0, abs=1e-14)      # fully corrected = oracle
    assert phi['rho'] == pytest.approx(0.0, abs=1e-14)            # nuisance error never changes the gain


def test_shapley_efficiency_random_game_and_interaction():
    rng = np.random.default_rng(1); P = list('abcd')
    v = {S: rng.normal(size=7) for S in CC.coalitions(P)}         # per-episode values
    v[frozenset()] = np.zeros(7)
    phi = CC.shapley_values(v, P)
    assert np.allclose(sum(phi.values()), v[frozenset(P)])
    # additive game: interactions vanish and phi = own contribution
    w = dict(a=1.0, b=-2.0, c=0.5, d=3.0)
    add = {S: sum(w[p] for p in S) for S in CC.coalitions(P)}
    I = CC.shapley_interaction(add, P)
    assert max(abs(x) for x in I.values()) < 1e-12
    assert all(abs(CC.shapley_values(add, P)[p] - w[p]) < 1e-12 for p in P)
    # pure complementarity of a and b
    comp = {S: float({'a', 'b'} <= S) for S in CC.coalitions(P)}
    assert CC.shapley_interaction(comp, P)[('a', 'b')] == pytest.approx(1.0)


# ---------------------------------------------------------------- decision Jacobian
def test_covariance_identity_matches_autograd():
    g = torch.Generator().manual_seed(0)
    N, d, m = 500, 6, 2
    U = torch.randn(N, m, generator=g); Wt = torch.randn(N, d, generator=g)
    z = torch.randn(d, requires_grad=True)
    R = torch.tanh(Wt @ z) + 0.1 * (Wt @ z) ** 2
    a, w = CC.mppi_mean(R, U, 0.3)
    J = torch.stack([torch.autograd.grad(a[i], z, retain_graph=True)[0] for i in range(m)])
    gR = torch.autograd.functional.jacobian(lambda zz: torch.tanh(Wt @ zz) + 0.1 * (Wt @ zz) ** 2, z.detach())
    Jc = CC.mppi_jacobian(w.detach(), U, gR, 0.3)
    assert torch.allclose(J, Jc, atol=1e-12)


def test_mppi_closed_form_limits():
    M, N = L.open_loop(20)
    K_open = np.linalg.solve(M, N)[0]
    assert np.abs(K_open - L.K0[0, :2]).max() < 1e-10                     # open-loop first gain = LQR gain
    assert np.abs(L.mppi_closed_form(M, N, 1e-9, 3.0) + L.K0[0, :2]).max() < 1e-6


def test_mppi_closed_form_monte_carlo():
    M, N = L.open_loop(20); lam, sig = 5.0, 3.0
    g = torch.Generator().manual_seed(1); U = torch.randn(200000, 20, generator=g) * sig
    Mt, Nt = torch.tensor(M), torch.tensor(N); s = torch.tensor([0.3, -0.5], requires_grad=True)
    Jc = torch.einsum('ni,ij,nj->n', U, Mt, U) + 2 * U @ (Nt @ s)
    a, _ = CC.mppi_mean(-Jc, U[:, :1], lam)
    ga = torch.autograd.grad(a[0], s)[0].numpy()
    assert np.allclose(ga, L.mppi_closed_form(M, N, lam, sig), rtol=0.03)


def test_dark_fraction():
    rng = np.random.default_rng(0); W = rng.normal(size=(10, 3))
    J_in = rng.normal(size=(4, 2, 3)) @ W.T
    Q, _ = np.linalg.qr(W); P = np.eye(10) - Q @ Q.T
    J_out = rng.normal(size=(4, 2, 10)) @ P
    assert np.allclose(CC.dark_fraction(J_in, W), 0, atol=1e-12)
    assert np.allclose(CC.dark_fraction(J_out, W), 1, atol=1e-12)


# ---------------------------------------------------------------- contrastive attribution
def test_contrastive_completeness_quadratic_one_point():
    rng = np.random.default_rng(3); A = rng.normal(size=(6, 6)); Q = torch.tensor(A @ A.T); b = torch.tensor(rng.normal(size=6))
    Rw = lambda U: -(torch.einsum('pi,ij,pj->p', U[..., 0], Q, U[..., 0]) + U[..., 0] @ b)
    Rm = lambda U: Rw(U) + 0.3 * U[:, 2, 0] ** 2
    uA, uB = torch.randn(6, 1), torch.randn(6, 1)
    am, mm = CC.path_attribution(Rm, uA, uB, n_steps=1); aw, mw = CC.path_attribution(Rw, uA, uB, n_steps=1)
    assert abs(am.sum() - mm) < 1e-12 and abs(aw.sum() - mw) < 1e-12
    eA = float(Rm(uA[None]) - Rw(uA[None])); eB = float(Rm(uB[None]) - Rw(uB[None]))
    assert abs((am - aw).sum() - (eA - eB)) < 1e-12
    assert np.abs(np.delete(am - aw, 2)).max() < 1e-12                       # planted error lives on step 2 only


def test_contrastive_jump_term():
    # a return with a unit jump on the path: attribution misses exactly the jump
    R = lambda U: U[:, 0, 0] + (U[:, 1, 0] > 0.5).double()
    uA = torch.tensor([[1.0], [1.0]]); uB = torch.zeros(2, 1)
    a, m = CC.path_attribution(R, uA, uB, n_steps=64)
    assert abs(m - a.sum() - 1.0) < 1e-12


# ---------------------------------------------------------------- abduction
@pytest.mark.parametrize('K', [4, 8, 16])
def test_abduction_lg_oracle_values(K):
    o = L.abduction_lg(K)
    assert o['abducts'] == pytest.approx(1.0, abs=1e-12)
    assert o['shrink'] == pytest.approx(0.75, abs=1e-12)
    assert o['fixed_mean_mu'] == pytest.approx(o['fixed_mean_mu_theory'], abs=1e-12) and o['fixed_mean_mu'] <= 0
    assert o['fixed_mu0.9'] == pytest.approx(o['fixed_mu0.9_theory'], abs=1e-12)


def test_abduction_score_properties():
    rng = np.random.default_rng(0); n = 200000
    eps = rng.uniform(0.5, 2.0, n); z = rng.normal(size=n)
    D = z + np.exp(-eps)                                          # contrast depends on observable z and exogenous eps
    cate = z + np.exp(-eps).mean()                                # E[D | z]
    assert CC.abduction_score(D, D, cate)['A'] == pytest.approx(1.0)
    assert CC.abduction_score(cate, D, cate)['A'] == pytest.approx(0.0, abs=1e-12)
    assert CC.abduction_score(z + 0.3, D, cate)['A'] < 0          # any z-only rule scores <= 0
    Dc = rng.permutation(np.exp(-eps)) + z                        # independent copy of the exogenous part
    assert CC.abduction_score(Dc, D, cate)['A'] == pytest.approx(-1.0, abs=0.02)
    r = CC.abduction_score(0.5 * D + 0.5 * cate, D, cate)
    assert r['A'] == pytest.approx(0.75, abs=1e-9)
    assert r['A'] == pytest.approx(1 - r['bias_term'] - r['var_term'], abs=1e-12)


# ---------------------------------------------------------------- violation of expectation
def test_voe_lg_signature_scaling():
    A = L.A_of(1.0); Qn = L.Q_of(0.1); Rn = np.array([[0.02 ** 2]]); B = np.array([[L.h ** 2], [L.h]])
    r0, _ = L.voe_signature(A, B, A, 0 * B, 0.0, 0.5, Qn, Rn)
    for beta in [1.0, 0.86, 0.5]:
        rl, _ = L.voe_signature(A, B, A, beta * B, 0.0, 0.5, Qn, Rn)
        assert np.allclose(rl, (1 - beta) * r0, atol=1e-14)
    r1, S1 = L.voe_signature(A, B, A, B, 0.0, 0.5, Qn, Rn)
    assert L.voe_dprime(r1, S1) == 0.0


def test_voe_summary_twin_identities():
    rng = np.random.default_rng(0); s0 = rng.gamma(2, size=1000); sv = s0 + 1.0
    ideal = CC.voe_summary(sv, s0.copy(), s0)                     # ideal observer: twin == baseline path by path
    assert ideal['specificity'] == pytest.approx(1.0) and ideal['dprime_twin'] == pytest.approx(ideal['dprime_violation'])
    ign = CC.voe_summary(sv, sv.copy(), s0)                       # action-ignoring: twin == violation path by path
    assert ign['dprime_twin'] == 0.0 and ign['specificity'] == pytest.approx(0.0)


def test_gated_shuffle_and_psi_minus_one():
    """v6: an independent copy with the law of Delta gives Psi ~ -1; a shuffle whose units leave the gate does not,
    and gating restores it."""
    rng = np.random.default_rng(0)
    mu = rng.uniform(0.5, 2, 4000); f = lambda m: 1.0 / m                      # contrast depends only on mu
    D = f(mu)
    perm, keep = CC.gated_shuffle(mu, lambda m: np.ones(len(m), bool), rng)
    assert abs(CC.abduction_score(f(perm), D)['A'] + 1) < 0.1
    # broken gate: shuffled units with low mu 'hit a wall' and their contrast jumps
    broken = np.where(perm < 0.6, f(perm) + 5.0, f(perm))
    assert CC.abduction_score(broken, D)['A'] < -2
    perm2, keep2 = CC.gated_shuffle(mu, lambda m: m >= 0.6, np.random.default_rng(1))
    Dk, Pk = D[keep2], f(perm2)[keep2]
    assert abs(CC.abduction_score(Pk, Dk)['A'] + 1) < 0.25
