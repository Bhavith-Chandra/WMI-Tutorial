"""Tests for Group A ("The ideal observer"): novel/observer_*.py.
Oracle tests assert the closed-form identities of the chapter on the spring-ball linear-Gaussian world to
numerical tolerance; Monte-Carlo tests check that the data estimators recover the closed-form values; PushBall
smoke tests run only when the saved models / SMC outputs exist."""
import os, sys
import numpy as np
import pytest

from wmi_audit.novel import observer_core as OC                      # noqa: E402
from wmi_audit.novel.observer_lg import LGWorld, lg_report            # noqa: E402

W = LGWorld()
ZOO = W.zoo()
EXP = 'experiments/out'


# ------------------------------------------------------------------ Method 1: belief sufficiency (closed form)
@pytest.mark.parametrize('name', list(ZOO))
def test_sufficiency_identity_exact(name):
    M, N, _ = ZOO[name]
    s = W.sufficiency(M, N)
    np.testing.assert_allclose(s['r2_true'], s['identity_pred'], atol=1e-10)
    np.testing.assert_allclose(s['bayes_r2'], s['bayes_r2_from_joint'], atol=1e-10)
    assert np.all(s['r2_true'] <= s['bayes_r2'] + 1e-12)            # ceiling
    assert np.all((s['info_fraction'] >= -1e-12) & (s['info_fraction'] <= 1 + 1e-9))


def test_kalman_is_sufficient_and_suboptimal_models_are_not():
    M, N, _ = ZOO['exact Kalman']; s = W.sufficiency(M, N)
    np.testing.assert_allclose(s['sufficiency'], [1, 1], atol=1e-10)
    np.testing.assert_allclose(s['info_fraction'], [1, 1], atol=1e-8)
    for nm in ('gain x0.3', 'assumes 100x obs noise', 'window L=2'):
        M, N, _ = ZOO[nm]; assert W.sufficiency(M, N)['sufficiency'][1] < 0.9
    # pinned values used in the text
    M, N, _ = ZOO['gain x0.3']; s = W.sufficiency(M, N)
    np.testing.assert_allclose(s['sufficiency'], [0.9860, 0.8116], atol=5e-4)
    np.testing.assert_allclose(W.sufficiency(*ZOO['exact Kalman'][:2])['bayes_r2'], [0.9951, 0.7968], atol=5e-4)


def test_wrong_friction_is_sufficient_but_wrong():
    M, N, A_own = ZOO['wrong friction (mu=2)']
    assert W.sufficiency(M, N)['sufficiency'].min() > 0.999
    inn = W.innovation(M, N, A_own)
    assert inn['own']['excess_ratio'] > 1.04 and inn['refit']['excess_ratio'] < 1.001     # knows, misuses


# ------------------------------------------------------------------ Method 2: gain calibration (closed form)
def test_kalman_gain_equals_oracle_gain():
    M, N, A_own = ZOO['exact Kalman']; g = W.gain(M, N, A_own)
    np.testing.assert_allclose(g['K_oracle'], W.K[:, 0], atol=1e-10)
    np.testing.assert_allclose(g['ratio'], [1, 1], atol=1e-10)


@pytest.mark.parametrize('name', ['gain x0.3', 'gain x3', 'wrong friction (mu=2)', 'assumes 100x obs noise'])
def test_best_linear_update_beats_model(name):
    M, N, A_own = ZOO[name]; g = W.gain(M, N, A_own)
    assert np.all(g['post_mse_best_linear'] <= g['post_mse_model'] + 1e-15)
    assert np.abs(g['ratio'] - 1).max() > 0.05


def test_gain_ratios_pinned():
    np.testing.assert_allclose(W.gain(*ZOO['gain x0.3'])['ratio'], [0.219, 0.440], atol=2e-3)
    np.testing.assert_allclose(W.gain(*ZOO['gain x3'])['ratio'], [1.272, 1.995], atol=2e-3)


def test_gain_theorem_nonlinear_monte_carlo():
    """If the posterior readout is E[s | F_t], K_M = K* for any F_t-measurable regressor, in a nonlinear world."""
    rng = np.random.default_rng(0); n = 400000
    X = rng.normal(size=(n, 2)); prior = 0.3 * np.sin(X[:, 0])                     # prior: any F_t-measurable fn
    post = np.tanh(2 * X[:, 0]) + X[:, 1] + X[:, 1] ** 2                            # = E[s | X]
    s = post + rng.standard_t(5, size=n) * 0.7                                      # non-Gaussian noise, mean 0
    g = OC.gain_audit(post, prior, s, X)
    assert abs(g['ratio'] - 1) < 0.01
    g2 = OC.gain_audit(prior + 0.5 * (post - prior), prior, s, X)                   # half-gain model
    assert abs(g2['ratio'] - 0.5) < 0.01


# ------------------------------------------------------------------ Method 3: innovation audit (closed form)
@pytest.mark.parametrize('name', [k for k in ZOO if ZOO[k][2] is not None])
def test_excess_identity_exact(name):
    M, N, A_own = ZOO[name]; inn = W.innovation(M, N, A_own)
    np.testing.assert_allclose(inn['own']['ms'], inn['own']['identity_rhs'], rtol=1e-10)
    assert inn['own']['excess_ratio'] >= 1 - 1e-12
    assert inn['refit']['ms'] <= inn['own']['ms'] + 1e-15          # refit class contains the own prediction
    assert inn['own']['r2_window'] <= inn['own']['r2_full_past'] + 1e-12


def test_kalman_innovation_is_white_and_minimal():
    M, N, A_own = ZOO['exact Kalman']; inn = W.innovation(M, N, A_own)
    assert abs(inn['own']['excess_ratio'] - 1) < 1e-10 and abs(inn['own']['r2_window']) < 1e-10


@pytest.mark.parametrize('c', [0.5, 1.0, 2.0])
def test_orthogonality_cannot_certify(c):
    b = W.blind_spot_predictor(L=8, c=c)
    assert abs(b['r2_window']) < 1e-12                              # passes the window orthogonality test exactly
    np.testing.assert_allclose(b['excess_ratio'], 1 + c ** 2 * b['var_xi'] / (W.P[0, 0] + W.R[0, 0]), rtol=1e-10)
    assert b['excess_ratio'] > 1.2                                  # ... yet is strictly worse than Bayes


# ------------------------------------------------------------------ estimators on simulated spring-ball data
def _simulate_lg(T=200000, seed=1):
    rng = np.random.default_rng(seed)
    Lq = np.linalg.cholesky(W.Q + 1e-15 * np.eye(2)); s = np.zeros(2); S, O = [], []
    for _ in range(T):
        s = W.A @ s + Lq @ rng.normal(size=2); S.append(s); O.append(s[0] + W.sv * rng.normal())
    return np.array(S), np.array(O)


def _run_filter(A_own, K_own, O):
    z = np.zeros(2); post, prior = [], []
    for o in O:
        zp = A_own @ z; z = zp + K_own[:, 0] * (o - zp[0]); prior.append(zp); post.append(z.copy())
    return np.array(post), np.array(prior)


@pytest.fixture(scope='module')
def lg_data():
    return _simulate_lg()


def test_estimators_recover_closed_form(lg_data):
    S, O = lg_data; burn = 200
    mk, _ = _run_filter(W.A, W.K, O)
    for name in ('exact Kalman', 'gain x0.3'):
        M, N, A_own = ZOO[name]
        post, prior = _run_filter(A_own, N, O)
        sl = slice(burn, None); g = np.arange(len(O))[sl] // 1000        # pseudo-episodes of 1000 steps
        vh = OC.crossfit_ridge(post[sl], S[sl], g); mh = OC.crossfit_ridge(post[sl], mk[sl], g)
        est = OC.sufficiency_from_oof(S[sl], mk[sl], vh, mh)
        cf = W.sufficiency(M, N)
        np.testing.assert_allclose(est['sufficiency'], cf['sufficiency'], atol=0.01)
        np.testing.assert_allclose(est['r2_true'], est['identity_pred'], atol=0.01)
        e = (O - prior[:, 0])[sl][:, None]
        for j in (0, 1):
            ga = OC.gain_audit(post[sl, j], prior[sl, j], S[sl, j], e)
            assert abs(ga['ratio'] - W.gain(M, N, A_own)['ratio'][j]) < 0.03
        eb = (O - (W.A @ np.vstack([np.zeros(2), mk[:-1]]).T)[0])[sl]
        X = OC.excess_ratio(e[:, 0], eb)[0]
        assert abs(X / W.innovation(M, N, A_own)['own']['excess_ratio'] - 1) < 0.03


def test_grouped_cv_r2_null_is_zero():
    rng = np.random.default_rng(3); X = rng.normal(size=(30000, 20)); y = rng.normal(size=30000)
    r, _ = OC.grouped_cv_r2(X, y, np.arange(30000) // 50)
    assert abs(r[0]) < 0.01


def test_lg_report_serialises():
    import json
    json.dumps(lg_report(), default=float)


# ------------------------------------------------------------------ PushBall smoke tests
needs_pb = pytest.mark.skipif(not os.path.exists(f'{EXP}/belief_smc_test.npz'), reason='PushBall SMC output absent')


@needs_pb

def test_flag_reproduces_saved_flag():
    from wmi_audit import pushball as P
    from wmi_audit.novel.observer_smc import flag_failures
    d = P.load_data(f'{EXP}/data.npz')['test']; B = np.load(f'{EXP}/belief_smc_test.npz')
    f = flag_failures(d['obs'], d['mask'], B['pred_m'])
    assert (f == np.load(f'{EXP}/belief_smc_test_flag.npy')).all() and f.sum() == 50


@needs_pb

def test_smc_small_run_is_sane():
    from wmi_audit import pushball as P
    from wmi_audit.novel.observer_smc import run_smc
    d = P.load_data(f'{EXP}/data.npz')['test']; dd = {k: v[:4] for k, v in d.items()}
    r = run_smc(dd, P.MU_TRAIN, n_part=200, k_moves=1, rng=np.random.default_rng(0))
    err = np.abs(r['post_m'][:, 8:, :2] - dd['states'][:, 8:, :2]).max()
    assert err < 0.05 and np.isfinite(r['pred_v']).all()


@needs_pb

def test_pushball_rows_shapes():
    from wmi_audit import pushball as P
    from wmi_audit.novel import observer_pushball as OP
    d = {k: v[:20] for k, v in P.load_data(f'{EXP}/data.npz')['test'].items()}
    B = {k: v[:20] for k, v in dict(np.load(f'{EXP}/belief_smc_test.npz')).items()}
    m = P.load_model('trained', 0, model_dir=EXP)
    h, hp, pred = OP.run_model(m, d)
    assert h.shape == (20, 64, 64) and np.isnan(hp[:, 0]).all() and pred.shape == (20, 64, 2)
    st = OP.strata(d, B)
    assert (st['clear'] <= st['visible']).all()
    G = OP.gain_rows(h, hp, d); t = OP.gain_table(G['post'], G['prior'], G['truth'], G['e'])
    assert set(t) == set(OP.VARS)


def test_nonlinear_aux_head_shapes():
    """v6 positive control with a nonlinear friction head: forward pass, head shape, load/save round trip."""
    import torch, tempfile, os
    from wmi_audit.novel.observer_models import AuxFrictionWMNonlinear, load_aux
    m = AuxFrictionWMNonlinear(S=5.0)
    h = torch.zeros(3, 7, 64)
    assert m.mu_hat(h).shape == (3, 7)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'm.pt'); torch.save(m.state_dict(), p)
        m2 = load_aux(p, nonlinear=True)
        assert torch.allclose(m2.mu_hat(h), m.mu_hat(h))
