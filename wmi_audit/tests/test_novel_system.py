"""Group B ("The imagined system") oracle tests: exact Hankel singular values, poles, frequency responses and
invariants on the spring-ball linear-Gaussian world (closed forms), plus one PushBall smoke test."""
import os
import numpy as np
import pytest
import torch
from wmi_audit import oracle as O
from wmi_audit.novel import system_realization as R, system_frequency as F, system_conservation as Cn

h = O.H_STEP; B = O.B_of(); C = O.C_OBS


def closed_form_hankel_sv(A, K):
    """Singular values of the r x s Hankel from the exact observability/controllability factors (H = O_r Q_s)."""
    r, s = R.default_shape(K)
    Ob = np.vstack([C @ np.linalg.matrix_power(A, i) for i in range(r)])
    Qc = np.hstack([np.linalg.matrix_power(A, j) @ B for j in range(s)])
    return np.linalg.svd(Ob @ Qc, compute_uv=False)


# ---------------------------------------------------------------- method 1: realization
@pytest.mark.parametrize('mu', [0.5, 1.0, 2.0])
def test_hankel_svs_and_poles_exact(mu):
    A = O.A_of(mu); G = R.markov_lti(A, B, C, 24)
    sv = R.hankel_svs(G, normalize=False)
    assert np.allclose(sv[:2], closed_form_hankel_sv(A, 24)[:2], rtol=1e-10)
    assert sv[2] < 1e-12 * sv[0]                                     # McMillan degree 2
    assert R.hausdorff(R.poles(G, 2), np.linalg.eigvals(A)) < 1e-10
    Ah = R.ho_kalman(G, 2)['A']
    assert abs((1 - np.linalg.det(Ah)) / h - mu) < 1e-9               # det A = 1 - mu h
    assert abs((2 - np.trace(Ah) - (1 - np.linalg.det(Ah))) / h ** 2 - 1.0) < 1e-8   # kappa = 1


def test_spring_poles_value():
    lam = R.poles(R.markov_lti(O.A_of(1.0), B, C, 24), 2)
    assert np.allclose(np.sort_complex(lam), [0.945 - 0.08351646544245034j, 0.945 + 0.08351646544245034j], atol=1e-12)


def test_wide_model_with_junk_modes_has_world_hankel():
    rng = np.random.default_rng(0); A = O.A_of(1.0); n = 5; T = rng.normal(size=(n, n))
    Ab = np.zeros((n, n)); Ab[:2, :2] = A; Ab[2, 2] = 0.99; Ab[3, 3] = 0.5; Ab[4, 4] = 0.9; Ab[3, 0] = 0.3
    Bb = np.vstack([B, [[0], [1.0], [0]]]); Cb = np.hstack([C, [[0.7, 0, 0]]])
    Gw = R.markov_lti(T @ Ab @ np.linalg.inv(T), T @ Bb, Cb @ np.linalg.inv(T), 24)
    G = R.markov_lti(A, B, C, 24)
    assert np.abs(Gw - G).max() < 1e-13
    assert np.allclose(R.hankel_svs(Gw, normalize=False)[:2], R.hankel_svs(G, normalize=False)[:2], rtol=1e-10)
    assert R.hankel_svs(Gw)[2] < 1e-12


def test_markov_invariant_under_nonlinear_conjugacy():
    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(1); A = O.A_of(1.0)
    L = torch.tensor(rng.normal(size=(3, 3)) + 2 * np.eye(3)); Li = torch.linalg.inv(L)
    At, Bt = torch.tensor(A), torch.tensor(B[:, 0])
    phi = lambda s, j: torch.stack([s[:, 0], s[:, 1] + 0.5 * torch.sin(s[:, 0]), j], 1) @ L.T
    def phinv(z):
        u = z @ Li.T; return torch.stack([u[:, 0], u[:, 1] - 0.5 * torch.sin(u[:, 0])], 1), u[:, 2]
    def step(z, a):
        s, j = phinv(z); return phi(s @ At.T + a[:, :1] * Bt, 0.7 * j)
    read = lambda z: phinv(z)[0][:, :1]
    z0 = phi(torch.tensor(rng.normal(size=(4, 2))), torch.tensor(rng.normal(size=4)))
    G, _ = R.imagined_markov(step, read, z0, 12, 1)
    torch.set_default_dtype(torch.float32)
    assert np.abs(G - R.markov_lti(A, B, C, 12)[None]).max() < 1e-12


def test_free_forced_consistency_and_two_physics():
    A1, A2 = O.A_of(1.0), O.A_of(2.0); x0 = np.array([0.3, 1.0])
    pf = R.poles(R.free_response_lti(A1, C, x0, 24)[:, :, 0].reshape(-1, 1, 1), 2)
    pF = R.poles(R.markov_lti(A1, B, C, 24), 2)
    assert R.hausdorff(pf, pF) < 1e-10                                       # consistent model
    A4 = np.block([[A1, np.zeros((2, 2))], [np.zeros((2, 2)), A2]]); B4 = np.vstack([np.zeros((2, 1)), B]); C4 = np.hstack([C, C])
    pf4 = R.poles(R.free_response_lti(A4, C4, np.r_[x0, 0, 0], 24)[:, :, 0].reshape(-1, 1, 1), 2)
    pF4 = R.poles(R.markov_lti(A4, B4, C4, 24), 2)
    assert R.hausdorff(pf4, np.linalg.eigvals(A1)) < 1e-10 and R.hausdorff(pF4, np.linalg.eigvals(A2)) < 1e-10


def test_pushball_world_markov_and_order():
    s0 = np.array([[0.4, 0.6, 0.2, -0.1, 1.3]])
    from wmi_audit import pushball as P
    G = R.world_markov_fd(P.step_np, s0, 12, 2, lambda s: s[:, :2], eps=1e-4)[0]
    assert np.abs(G[:, [0, 1], [0, 1]] - R.pushball_markov_true(1.3, 12)[:, None]).max() < 1e-10
    sv = R.hankel_svs(G); assert abs(sv[1] - 1) < 1e-8 and sv[4] < 1e-9        # order 4 = 2 per axis, isotropic
    d, lam = R.dominant_pole(np.diff(np.r_[0, G[:, 0, 0]]), 2); assert abs(d - (1 - 1.3 * h)) < 1e-9


def test_oymak_ozay_bound_holds():
    rng = np.random.default_rng(2); A = O.A_of(1.0); G = R.markov_lti(A, B, C, 24)
    for Gh in [R.markov_lti(O.A_of(1.1), B, C, 24), G + 1e-4 * rng.normal(size=G.shape)]:
        b = R.ho_kalman_A_bound(G, Gh, 2); assert b['valid']
        At, Ah = R.ho_kalman(G, 2)['A'], R.ho_kalman(Gh, 2)['A']
        assert R.hausdorff(np.linalg.eigvals(At), np.linalg.eigvals(Ah)) <= R.elsner_pole_bound(np.linalg.norm(At, 2), np.linalg.norm(Ah, 2), b['bound_A_F'], 2)


def test_lesion_scales_markov_exactly():
    A = O.A_of(1.0)
    assert np.allclose(R.markov_lti(A, 0.8 * B, C, 12), 0.8 * R.markov_lti(A, B, C, 12), rtol=1e-14)


# ---------------------------------------------------------------- method 2: frequency response
@pytest.mark.parametrize('w', [0.1, 0.3, 1.0, 3.0])
def test_frf_estimator_exact(w):
    A = O.A_of(1.0); fv = np.diff(np.r_[0, R.markov_lti(A, B, C, 600)[:, 0, 0]])
    Hex = F.frf_lti_exact(A, B, C, w) * (1 - np.exp(-1j * w))
    assert abs(F.frf_lti_dtft(fv, w) - Hex) < 1e-12                           # DTFT of Markov parameters
    K, burn, a = 40, 12, 0.3 * np.sin(w * np.arange(40)); x = np.zeros(2); ys = []
    for j in range(K): x = A @ x + B[:, 0] * a[j]; ys.append(x[0])
    assert abs(F.frf_from_response(np.array(ys), w, 0.3, burn) - F.frf_window_lti(fv, w, 0.3, K, burn)) < 1e-14


@pytest.mark.parametrize('w', [0.15, 1.0, 3.0])
def test_pushball_frf_long_window_converges(w):
    fv = F.pushball_velocity_markov(1.3, 400)
    assert abs(F.frf_window_lti(fv, w, 0.3, 200, 150) / F.pushball_frf_exact(1.3, w) - 1) < 1e-8


def test_wrong_friction_error_confined_to_resonance():
    A1, A2 = O.A_of(1.0), O.A_of(2.0)
    r = lambda w: abs(F.frf_lti_exact(A2, B, C, w) / F.frf_lti_exact(A1, B, C, w))
    assert abs(r(0.1) - 0.5) < 1e-3 and all(abs(r(w) - 1) < 0.06 for w in [1.0, 2.0, 3.0])


def test_ljung_prediction_exact_for_least_squares():
    g0 = F.pushball_velocity_markov(1.3, 300) / 0.01
    th_ar, th_w = F.fir_limit_fit(g0, 4, 0.9), F.fir_limit_fit(g0, 4, 0.0)
    assert np.allclose(th_w, g0[:4], rtol=1e-12)                              # white input: truncation
    tt = F.fir_fit_time_domain(g0, 4, 0.9, 200000, np.random.default_rng(5)); assert np.abs(th_ar - tt).max() < 0.05
    rel = lambda th, w: abs(F.frf_lti_dtft(th, w) / F.frf_lti_dtft(g0, w) - 1)
    assert rel(th_ar, 0.15) < rel(th_w, 0.15) and rel(th_ar, 3.0) > 5 * rel(th_w, 3.0)
    assert abs(rel(th_w, 1.0) - 0.87 ** 4) < 1e-10                           # white: |error| = d^L at every omega


def test_ar1_spectrum_values():
    assert np.allclose(F.ar1_spectrum(np.array([1.0, 3.0]), 0.9), [0.01 / (1.81 - 1.8 * np.cos(1.0)), 0.01 / (1.81 - 1.8 * np.cos(3.0))])


# ---------------------------------------------------------------- method 3: conservation
def test_undamped_spring_conserves_exactly_its_shadow_energy():
    cnt, sv, forms = Cn.conserved_quadratics(O.A_of(0.0)); M = forms[0] / forms[0][0, 0]
    assert cnt == 1 and np.allclose(M, [[1, -h / 2], [-h / 2, 1]], atol=1e-12)


@pytest.mark.parametrize('mu', [0.1, 0.5, 1.0])
def test_damped_spring_conserves_nothing_and_rate_is_det(mu):
    A = O.A_of(mu); cnt, sv, _ = Cn.conserved_quadratics(A, tol=1e-9)
    assert cnt == 0 and sv[0] > 1e-3
    assert np.allclose(np.abs(np.linalg.eigvals(A)) ** 2, 1 - mu * h, atol=1e-12)


def test_invariant_count_gauge_free_and_pullback():
    rng = np.random.default_rng(3); T = rng.normal(size=(2, 2)); A0 = O.A_of(0.0)
    cnt, _, f = Cn.conserved_quadratics(T @ A0 @ np.linalg.inv(T)); Ms = Cn.pullback_form(f[0], T)
    assert cnt == 1 and np.allclose(Ms / Ms[0, 0], [[1, -h / 2], [-h / 2, 1]], atol=1e-10)


def test_trajectory_search_with_gates():
    rng = np.random.default_rng(4); T = rng.normal(size=(2, 2))
    def trajs(mu):
        S = rng.normal(size=(200, 2)); out = [S]
        for _ in range(59): S = S @ O.A_of(mu).T; out.append(S)
        return np.stack(out, 1) @ T.T
    assert len(Cn.invariant_search(Cn.quad_features(trajs(0.0)), 1e-8, 0.1)['passed']) == 1
    assert len(Cn.invariant_search(Cn.quad_features(trajs(1.0)), 1e-8, 0.1)['passed']) == 0


def test_pooled_velocity_audit_planted():
    rng = np.random.default_rng(5); v0 = rng.normal(size=(100, 2))
    for d, cnt in [(1.0, 3), (0.86, 0)]:
        V = np.stack([v0 * d ** k for k in range(20)], 1); r = Cn.pooled_velocity_audit(V, 0, 10)
        assert r['ok'] and r['count'] == cnt and np.allclose(r['eig2'], d ** 2)
    assert Cn.pooled_velocity_audit(np.zeros((50, 20, 2)), 0, 10)['reason'] == 'excitation'
    V1 = np.stack([np.tile([[1.0, 0.5]], (30, 1)) * 0.9 ** k for k in range(20)], 1)   # one heading only
    assert Cn.pooled_velocity_audit(V1, 0, 10)['reason'] == 'identifiability'


# ---------------------------------------------------------------- PushBall smoke test
MODELS = os.path.join(os.path.dirname(__file__), '..', 'models')


@pytest.mark.pushball
@pytest.mark.skipif(not os.path.exists(os.path.join(MODELS, 'model_trained_s0.pt')), reason='saved PushBall models absent')
def test_pushball_lesion_recovered_exactly():
    from wmi_audit import pushball as P
    m = P.WorldModel(S=5.0); m.load_state_dict(torch.load(os.path.join(MODELS, 'model_trained_s0.pt'))); m.eval()
    h0 = m.h0.detach().expand(4, -1).clone() + 0.01 * torch.randn(4, 64)
    G, _ = R.imagined_markov(lambda z, a: m.F(z, a), m.dec, h0, 8, 2)
    G8, _ = R.imagined_markov(lambda z, a: m.F(z, a), m.dec, h0, 8, 2, gain=0.8)
    assert np.allclose(G8, 0.8 * G, rtol=1e-4, atol=1e-9)
