"""PushBall smoke tests on the saved v4 seed-0 model (skipped if the weights are absent)."""
import os
import numpy as np
import pytest
import torch
from wmi_audit import pushball as PB, probes, gramian, belief_diff, edits, adapters, stake

HAVE = os.path.exists(os.path.join(PB.MODEL_DIR, 'model_trained_s0.pt'))
pytestmark = [pytest.mark.pushball, pytest.mark.skipif(not HAVE, reason='saved PushBall models not found')]


@pytest.fixture(scope='module')
def setup():
    rng = np.random.default_rng(0)
    d = PB.gen_episodes(rng, 200, PB.MU_TRAIN)
    m = PB.load_model('trained', 0); ad = adapters.TorchRSSMAdapter(m)
    Z = ad.encode(d['obs'], d['mask'], d['actions'])
    return d, m, ad, Z


def test_env_step_matches_law():
    s = np.array([[0.5, 0.5, 0.3, -0.2, 1.0]]); a = np.array([[1.0, 0.0]])
    s1, col = PB.step_np(s, a)
    assert np.allclose(s1[0, 2:4], [(1 - 0.1) * 0.3 + 0.1, 0.9 * -0.2]) and not col[0]


def test_probe_reads_position(setup):
    d, m, ad, Z = setup
    mask = np.zeros(d['mask'].shape); mask[:, 8:] = 1
    p = probes.RidgeProbe().fit(Z[:150], d['states'][:150, :, :2], mask[:150])
    r2 = 1 - ((p.predict(Z[150:, 8:].reshape(-1, 64)) - d['states'][150:, 8:, :2].reshape(-1, 2)) ** 2).sum(0) / \
        ((d['states'][150:, 8:, :2].reshape(-1, 2) - d['states'][150:, 8:, :2].reshape(-1, 2).mean(0)) ** 2).sum(0)
    assert (r2 > 0.99).all()


def test_gramian_shapes_and_action_response(setup):
    d, m, ad, Z = setup
    z0 = torch.as_tensor(Z[:5, 24], dtype=torch.float32); acts = torch.as_tensor(d['actions'][:5, 24:32], dtype=torch.float32)
    J, G = gramian.readout_gramian(ad.prior_step, lambda z: ad.decode(z[None])[0], z0, acts)
    assert J.shape == (5, 2, 8, 2) and np.all(np.linalg.eigvalsh(G) > 0)


def test_belief_diff_on_simulator_and_model(setup):
    d, m, ad, Z = setup
    zero = np.zeros((200, 41, 2))
    true, _ = PB.rollout_np(d['states'][:, 16], zero[:, :40])
    pos = np.concatenate([d['states'][:, 16:17, :2], true[..., :2]], 1)
    mu, _ = belief_diff.fit_friction(pos, zero, PB.DT)
    ok = np.isfinite(mu)
    assert ok.sum() > 50 and np.abs(mu[ok] - d['states'][ok, 0, 4]).max() < 1e-6
    posm = np.concatenate([d['states'][:, 16:17, :2], ad.rollout_decoded(Z[:, 16], zero[:, :40])], 1)
    mum, _ = belief_diff.fit_friction(posm, zero, PB.DT)
    assert np.isfinite(mum).sum() > 50


def test_joint_edit_on_pushball(setup):
    d, m, ad, Z = setup
    p = probes.RidgeProbe(alphas=(1e-2,)).fit(Z, d['states'], np.ones(d['mask'].shape))
    Sigma = np.cov(Z[:, 8:].reshape(-1, 64).T)
    dz = edits.joint_edit_direction(p.W, np.array([0, 0, 0.3, 0, 0]), Sigma)
    z1 = Z[:, 24] + dz
    assert np.allclose(p.predict(z1) - p.predict(Z[:, 24]), [0, 0, 0.3, 0, 0], atol=1e-6)


def test_planner_audit_shapes(setup):
    d, m, ad, Z = setup
    rng = np.random.default_rng(1)
    cand = np.stack([PB.gen_actions(rng, 32, 10) for _ in range(5)])
    goal = rng.uniform(0.1, 0.9, (5, 1, 2))
    Pm = ad.rollout_decoded(np.repeat(Z[:5, 24], 32, 0), cand.reshape(-1, 10, 2)).reshape(5, 32, 10, 2)
    Tr, _ = PB.rollout_np(np.repeat(d['states'][:5, 24], 32, 0), cand.reshape(-1, 10, 2))
    rm = -np.linalg.norm(Pm[:, :, -1] - goal, axis=-1); rw = -np.linalg.norm(Tr[..., :2].reshape(5, 32, 10, 2)[:, :, -1] - goal, axis=-1)
    a = stake.planner_audit(rm, rw, rand_idx=np.zeros(5, int))
    assert a['xgap'].shape == (5,) and np.all(a['regret'] >= 0)
