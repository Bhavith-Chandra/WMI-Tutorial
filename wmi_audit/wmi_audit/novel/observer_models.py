"""Positive-control world model for the ideal-observer audits: the PushBall GRU world model with an auxiliary
friction head mu_hat = head(h_t), trained jointly with next-step prediction. Because the head is trained by
squared error against the true friction at every step, the loss-minimising head output is E[mu | o_<=t, a_<t],
the Bayes posterior mean; a model that reaches that optimum must hold the Bayes estimate of mu linearly-readably
(belief sufficiency S_mu near the Bayes ceiling) and update it by the right amount (gain ratio near 1)."""
import numpy as np
import torch
import torch.nn as nn

from wmi_audit import pushball as P

MU_C, MU_S = 1.25, 0.433   # centre/scale of the training friction range (uniform on [0.5, 2])


class AuxFrictionWM(P.WorldModel):
    def __init__(self, H=64, E=32, S=5.0):
        super().__init__(H=H, E=E, S=S)
        self.mu_head = nn.Linear(H, 1)

    def mu_hat(self, h):
        return MU_C + MU_S * self.mu_head(h)[..., 0]


class AuxFrictionWMNonlinear(AuxFrictionWM):
    """v6 positive control with a NONLINEAR friction head (64 -> 32 tanh -> 1). The loss-minimising head output is
    still the Bayes posterior mean, but the state need only hold it in a form that a small MLP can read, so a
    linear probe is no longer guaranteed to reach the head's R^2 (expert review M8)."""
    def __init__(self, H=64, E=32, S=5.0, width=32):
        super().__init__(H=H, E=E, S=S)
        self.mu_head = nn.Sequential(nn.Linear(H, width), nn.Tanh(), nn.Linear(width, 1))


def pred_loss(model, obs, mask, acts, span_rng=None, span_p=0.5, span_min=4, span_max=16):
    """Same next-step objective (with random imagination spans) as the paper's PushBall models; also returns h."""
    in_mask = mask.clone()
    if span_rng is not None:
        N, T = mask.shape
        for i in range(N):
            if span_rng.random() < span_p:
                L = span_rng.integers(span_min, span_max + 1); s = span_rng.integers(4, T - L)
                in_mask[i, s:s + L] = 1.0
    in_obs = obs * (1 - in_mask[..., None])
    h = model.filter(in_obs, in_mask, acts)
    N, T, H = h.shape
    hp = model.F(h[:, :-1].reshape(-1, H), acts[:, :-1].reshape(-1, 2))
    pred = model.dec(hp).reshape(N, T - 1, 2)
    vis = 1 - mask[:, 1:]
    err = ((pred - obs[:, 1:]) ** 2).sum(-1)
    return (err * vis).sum() / vis.sum(), h


def load_aux(path, S=5.0, nonlinear=False):
    m = (AuxFrictionWMNonlinear if nonlinear else AuxFrictionWM)(S=S); m.load_state_dict(torch.load(path)); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m
