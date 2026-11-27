"""Spring-ball linear-Gaussian oracle tests: every technique against a known answer."""
import numpy as np
import pytest
import torch
from wmi_audit import oracle, probes, gramian, edits, das, surprise, metamorphic, stake, belief_diff, disagreement, stats


@pytest.fixture(scope='module')
def sb():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(4, 4)) + 2 * np.eye(4)                  # non-orthogonal latent coordinates, 2 nuisance dims
    return oracle.SpringBall(n_nuisance=2, M=M, seed=0)


@pytest.fixture(scope='module')
def episodes(sb):
    rng = np.random.default_rng(1)
    S, O, A = sb.simulate(800, 60, rng)
    Z = sb.encode(O, A)
    return S, O, A, Z


# ---------------- probes ----------------
def test_probe_recovers_exact_kalman_r2(sb, episodes):
    S, O, A, Z = episodes
    mask = np.zeros(S.shape[:2]); mask[:, 20:] = 1                  # after the filter has converged
    tr, te = slice(0, 500), slice(500, 800)
    p = probes.RidgeProbe().fit(Z[tr], S[tr], mask[tr])
    r2 = stats.weighted_r2(S[te][mask[te] > 0], p.predict(Z[te][mask[te] > 0]))
    exact = 1 - np.diag(sb.S) / np.diag(sb.Ss)                      # R^2 of the posterior mean
    assert np.allclose(r2, exact, atol=0.02), (r2, exact)


def test_whitened_probe_invariant_to_reparametrisation(episodes):
    S, O, A, Z = episodes
    rng = np.random.default_rng(3)
    Mr = rng.normal(size=(4, 4)); Mr[:, 0] *= 50.0                   # badly scaled, non-orthogonal
    Z2 = Z @ Mr.T + rng.normal(0, 1e-3, Z.shape)
    mask = np.ones(S.shape[:2])
    p1 = probes.RidgeProbe(whiten=True, alphas=(1.0,)).fit(Z, S, mask)
    p2 = probes.RidgeProbe(whiten=True, alphas=(1.0,)).fit(Z2, S, mask)
    assert np.allclose(p1.predict(Z[:5, 30]), p2.predict(Z2[:5, 30]), atol=1e-2)


def test_group_kfold_never_splits_an_episode():
    from sklearn.model_selection import GroupKFold
    g = np.repeat(np.arange(50), 10)
    for tr, va in GroupKFold(5).split(np.zeros(len(g)), groups=g):
        assert not set(g[tr]) & set(g[va])


def test_controls_and_shuffled_labels(episodes):
    S, O, A, Z = episodes
    rng = np.random.default_rng(4)
    mask = np.zeros(S.shape[:2]); mask[:, 20:] = 1
    feats = {'trained': (Z[:500], Z[500:]), 'last_obs': (O[:500], O[500:])}
    out = probes.probe_with_controls(feats, S[:500], S[500:], mask[:500], mask[500:], rng=rng, B=50)
    # position is in the last observation, velocity is not: margin ~0 for q, large for p
    assert out['margin'][1] > 0.5 and abs(out['margin'][0]) < 0.05
    assert out['binding_control'] == ['last_obs', 'last_obs']
    assert all(abs(v) < 0.02 for v in out['r2']['shuffled_labels'])
    lo, hi = out['margin_ci95']; assert lo[1] < out['margin'][1] < hi[1]


# ---------------- Lever: Gramian ----------------
def test_gramian_matches_closed_form_and_is_reparam_invariant(sb):
    z0 = torch.randn(7, sb.d, dtype=torch.float64); acts = torch.zeros(7, 8, 1, dtype=torch.float64)
    W = torch.as_tensor(sb.readout_state(), dtype=torch.float64)
    J, G = gramian.readout_gramian(sb.prior_step, lambda z: z @ W, z0, acts)
    assert J.shape == (7, 2, 8, 1)
    assert np.allclose(G, oracle.exact_gramian(sb.A, sb.B, 8), atol=1e-10)
    # rank 1 at K = 1, rank 2 for K >= 2
    for K, rank in [(1, 1), (2, 2), (8, 2)]:
        assert np.linalg.matrix_rank(oracle.exact_gramian(sb.A, sb.B, K), tol=1e-12) == rank
    # same Gramian in the identity-coordinate model (readout transported): invariant
    sb2 = oracle.SpringBall(n_nuisance=2, seed=0)
    W2 = torch.as_tensor(sb2.readout_state(), dtype=torch.float64)
    _, G2 = gramian.readout_gramian(sb2.prior_step, lambda z: z @ W2, z0, acts)
    assert np.allclose(G, G2, atol=1e-10)


def test_gramian_batched_equals_single_start(sb):
    torch.manual_seed(0)
    z0 = torch.randn(3, sb.d, dtype=torch.float64); acts = torch.randn(3, 5, 1, dtype=torch.float64)
    ro = lambda z: torch.tanh(z[..., :2])                        # nonlinear readout: per-start Jacobians differ
    Jb, _ = gramian.readout_gramian(sb.prior_step, ro, z0, acts)
    for i in range(3):
        Ji, _ = gramian.readout_gramian(sb.prior_step, ro, z0[i:i + 1], acts[i:i + 1])
        assert np.allclose(Jb[i], Ji[0])


def test_fd_gramian_matches(sb):
    def sim_final(s0, a):
        s = s0.copy()
        for k in range(a.shape[1]): s = s @ sb.A.T + a[:, k] @ sb.B.T
        return s
    _, G = gramian.fd_gramian(sim_final, np.zeros((2, 2)), np.zeros((2, 8, 1)))
    assert np.allclose(G, oracle.exact_gramian(sb.A, sb.B, 8), atol=1e-8)


# ---------------- Intervention: joint edit ----------------
def test_joint_edit_moves_one_holds_others():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(16, 5)); z = rng.normal(size=(100, 16)); delta = np.array([0, 0, 0.3, 0, 0])
    L = rng.normal(size=(16, 16)); Sigma = L @ L.T + 0.1 * np.eye(16)
    for Sg in [None, Sigma]:
        dz = edits.joint_edit_direction(W, delta, Sg)
        assert np.allclose(dz @ W, delta)
    # Mahalanobis-minimal edit is never larger in Mahalanobis norm than the Euclidean-minimal edit
    m_raw = edits.mahalanobis_norm(edits.joint_edit_direction(W, delta), Sigma)
    m_wh = edits.mahalanobis_norm(edits.joint_edit_direction(W, delta, Sigma), Sigma)
    assert m_wh <= m_raw + 1e-12


def test_random_control_norm_is_per_sample():
    rng = np.random.default_rng(1)
    dz = rng.normal(size=(600, 64)) * rng.uniform(0.1, 2, (600, 1))
    r = edits.random_control(dz, rng)
    assert np.allclose(np.linalg.norm(r, axis=1), np.linalg.norm(dz, axis=1))
    L = rng.normal(size=(64, 64)); Sigma = L @ L.T / 64 + 0.01 * np.eye(64)
    r = edits.random_control(dz, rng, Sigma)
    assert np.allclose(edits.mahalanobis_norm(r, Sigma), edits.mahalanobis_norm(dz, Sigma))


def test_support_filter_is_per_sample():
    rng = np.random.default_rng(2)
    bank = rng.normal(size=(20000, 8)) @ rng.normal(size=(8, 8))
    sf = edits.SupportFilter().fit(bank, rng)
    test = bank[:1000].copy(); test[::10] += 25.0                        # every 10th row far off support
    ok = sf(test)
    assert ok.shape == (1000,) and not ok[::10].any() and ok.mean() > 0.85


def test_agreement_per_k_with_informative_pairs():
    rng = np.random.default_rng(3)
    dw = rng.normal(size=(200, 4, 2)) * np.array([0.001, 0.05, 0.05, 0.05])[None, :, None]
    res = edits.agreement_by_k(0.5 * dw, dw, tau=0.02)
    assert res['informative_frac'][0] < 0.05 and np.allclose(res['slope'][1:], 0.5) and np.allclose(res['agreement'][1:], 0.75)


# ---------------- Intervention: DAS ----------------
def test_das_interchange_identity_and_orthogonality():
    rot = das.Rotation(6)
    U = rot.U.detach()
    assert torch.allclose(U @ U.T, torch.eye(6), atol=1e-5)
    z = torch.randn(4, 6)
    assert torch.allclose(das.interchange(U, z, z, 2), z, atol=1e-5)


def test_das_recovers_velocity_subspace_in_springball():
    """Orthogonal latent coordinates: an exact 1-D velocity subspace exists; DAS must find it (IIA ~1 >> null)."""
    rng = np.random.default_rng(5)
    Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    sb = oracle.SpringBall(n_nuisance=2, M=Q, seed=0)
    n, K = 2000, 4
    sbase = rng.multivariate_normal(np.zeros(2), sb.Ss, n); ssrc = rng.multivariate_normal(np.zeros(2), sb.Ss, n)
    nuis = rng.normal(0, 0.2, (n, 2)); nuis2 = rng.normal(0, 0.2, (n, 2))
    zb = np.c_[sbase, nuis] @ Q.T; zs = np.c_[ssrc, nuis2] @ Q.T
    acts = rng.normal(0, 1, (n, K, 1))
    def world(s, a):
        out = []
        for k in range(a.shape[1]):
            s = s @ sb.A.T + a[:, k] @ sb.B.T; out.append(s[:, :1])
        return np.stack(out, 1)
    scf = sbase.copy(); scf[:, 1] = ssrc[:, 1]
    y_cf, y_f = world(scf, acts), world(sbase, acts)
    t = lambda x: torch.as_tensor(x, dtype=torch.float32)
    step = lambda z, a: sb.prior_step(z, a)
    rot, info = das.train_das_restarts(step, sb.decode, t(zb[:1500]), t(zs[:1500]), t(acts[:1500]), t(y_cf[:1500]), 1,
                                      n_restarts=4, iters=300, lr=2e-2)
    res = das.iia(step, sb.decode, rot, t(zb[1500:]), t(zs[1500:]), t(acts[1500:]), t(y_cf[1500:]), t(y_f[1500:]), 1, tau=0.005)
    assert res['iia_inf'][-1] > 0.9 and res['null_inf'][-1] < 0.3, (res, info)


def test_das_rejects_inconsistent_indexing():
    z = torch.zeros(4, 3)
    with pytest.raises(AssertionError):
        das.train_das(lambda z, a: z, lambda z: z[:, :1], z, z, torch.zeros(4, 8, 1), torch.zeros(4, 9, 1), 1, iters=1)


# ---------------- Trust: surprise decomposition ----------------
def test_surprise_matches_innovation_covariance(sb, episodes):
    S, O, A, Z = episodes
    W = sb.readout_state()
    post = Z[:, 30:] @ W
    prior = np.einsum('ntd,ed->nte', Z[:, 29:-1], sb.Az) @ W                 # prior mean of the same steps
    upd = (post - prior).reshape(-1, 2)
    Sinn = sb.P[0, 0] + sb.R[0, 0]
    exact = sb.K @ np.array([[Sinn]]) @ sb.K.T                                # Cov(posterior - prior)
    assert np.allclose(np.cov(upd.T), exact, rtol=0.1)
    sh = surprise.shares(surprise.surprise(post.reshape(-1, 2), prior.reshape(-1, 2), np.sqrt(np.diag(sb.Ss))))
    ex_share = (np.diag(exact) / np.diag(sb.Ss)) / (np.diag(exact) / np.diag(sb.Ss)).sum()
    assert np.allclose(sh['sq_share'], ex_share, atol=0.03)


# ---------------- Law: metamorphic ----------------
def test_mirror_relation_exact_for_linear_model_and_detects_asymmetry(sb):
    rng = np.random.default_rng(6)
    z0 = rng.normal(size=(50, sb.d)); acts = rng.normal(size=(50, 10, 1))
    t = lambda x: torch.as_tensor(x, dtype=torch.float64)
    def predict(inp, bias=0.0):
        z, a = t(inp[0]), t(inp[1]); out = []
        for k in range(a.shape[1]):
            z = sb.prior_step(z, a[:, k]) + bias; out.append(sb.decode(z))
        return torch.stack(out, 1).numpy()
    tr = lambda inp: (-inp[0], -inp[1]); inv = lambda p: -p
    v, _ = metamorphic.violation(predict, (z0, acts), tr, inv)
    assert v.max() < 1e-10
    vb, _ = metamorphic.violation(lambda i: predict(i, 0.01), (z0, acts), tr, inv)
    assert vb.mean() > 0.01


# ---------------- Law: belief diff ----------------
def _pushball_free(mu, s0, acts, h=0.1, gain=1.0):
    p, q = s0[:, :2].copy(), s0[:, 2:].copy(); out = [p.copy()]
    for k in range(acts.shape[1]):
        q = (1 - mu[:, None] * h) * q + gain * acts[:, k] * h; p = p + q * h; out.append(p.copy())
    return np.stack(out, 1)


def test_belief_diff_recovers_friction_and_handles_masks():
    rng = np.random.default_rng(7); n = 20
    mu = rng.uniform(0.5, 2.0, n)
    s0 = np.c_[np.full((n, 2), 0.5), rng.normal(0, 0.3, (n, 2))]
    pos = _pushball_free(mu, s0, np.zeros((n, 40, 2)))
    mu_hat, _ = belief_diff.fit_friction(pos, np.zeros((n, 41, 2)), 0.1, margin=-1, min_ss=0)
    assert np.allclose(mu_hat, mu, atol=1e-8)
    assert belief_diff.pair_mask(pos).shape == (n, 39)
    acts = rng.normal(size=(n, 41, 2))
    pos = _pushball_free(mu, s0, acts[:, :40])                        # acts[:, i] = a_{t0+i}
    mu_hat, _ = belief_diff.fit_friction(pos, acts, 0.1, margin=-1)
    assert np.allclose(mu_hat, mu, atol=1e-8)
    # an action under-response (gain 0.86) biases the fixed-gain fit; the joint (c, g) fit removes the bias
    pos = _pushball_free(mu, s0, 0.86 * acts[:, :40])
    mu_b, _ = belief_diff.fit_friction(pos, acts, 0.1, margin=-1)
    mu_g, g = belief_diff.fit_friction(pos, acts, 0.1, margin=-1, fit_gain=True)
    assert np.abs(mu_b - mu).mean() > 1e-3 and np.allclose(mu_g, mu, atol=1e-8) and np.allclose(g, 0.86)


# ---------------- Stake ----------------
def test_omega_candidate_mean_is_unbiased_and_tighter():
    rng = np.random.default_rng(8); E, C = 3000, 256
    ret_w = rng.normal(0, 0.1, (E, C)); ret_m = ret_w + 0.02 + rng.normal(0, 0.03, (E, C))
    a = stake.planner_audit(ret_m, ret_w, rand_idx=rng.integers(0, C, E))
    assert abs(a['omega_mean'].mean() - a['omega_single'].mean()) < 3 * a['omega_single'].std() / np.sqrt(E)
    assert a['omega_mean'].std() < a['omega_single'].std()
    assert abs((a['xgap'] - a['omega_mean']).mean() - 0.02) < 1e-3          # constant bias is not selection optimism


def test_exchangeable_null_separates_winners_curse_from_error_seeking():
    rng = np.random.default_rng(9); E, C = 1500, 128
    ret_w = rng.normal(0, 0.1, (E, C))
    iid = stake.exchangeable_error_null(ret_w + rng.normal(0, 0.03, (E, C)), ret_w, rng, 50)
    assert abs(iid['excess'].mean()) < 0.002                                   # pure winner's curse: no excess
    feat = rng.random((E, C)) < 0.1                                           # a 'wall' region with extra optimism
    err = rng.normal(0, 0.03, (E, C)) + 0.08 * feat
    seek = stake.exchangeable_error_null(ret_w + err, ret_w, rng, 50)
    # errors concentrated in a region that is unrelated to real return are still exchangeable: no excess.
    # The null only detects dependence between model error and the candidates' real returns.
    assert abs(seek['excess'].mean()) < 0.003
    corr = stake.exchangeable_error_null(ret_w + 0.5 * np.maximum(ret_w, 0) + rng.normal(0, 0.03, (E, C)), ret_w, rng, 50)
    assert corr['excess'].mean() > 0.005                                       # error grows with real return: structured


# ---------------- Trust: disagreement ----------------
def test_disagreement_and_detector():
    rng = np.random.default_rng(10)
    tr = np.repeat(rng.normal(size=(1, 100, 5, 2)), 3, 0)
    assert np.allclose(disagreement.pairwise_disagreement(tr), 0)
    err = rng.random(1000); score = err + rng.normal(0, 0.01, 1000)
    rep = disagreement.detector_report(score, err)
    assert rep['auroc'] > 0.99 and rep['tpr_at_fpr_0.05'] > 0.9


def test_intervals():
    m, lo, hi = stats.seed_ci([1.0, 2.0, 3.0])
    assert np.isclose(m, 2) and np.isclose(hi - m, 4.302652729911275 * 1 / np.sqrt(3))
    mu, lo, hi = stats.bootstrap_mean(np.random.default_rng(0).normal(1, 1, 400), np.random.default_rng(1))
    assert lo < 1 < hi
