"""Adapter interface. An audit only needs five things from a world model:

    encode(obs, mask, actions) -> Z (N, T, d)    encoded (posterior / filtered) states, numpy
    prior_step(z, a)           -> z'              one transition with no observation, torch (differentiable)
    posterior_step(z, o, m, a) -> z'              one filtering step (optional; used by surprise and composition)
    decode(z)                  -> y               observation head, torch
    sample_noise(...)                              only for stochastic models (common random numbers); unused here

`TorchRSSMAdapter` wraps the PushBall models (common.WorldModel and the v5 planted variants). Deterministic models
need no noise; for stochastic latents pass the prior mean as prior_step or use finite differences with common
random numbers.
"""
import numpy as np
import torch


class TorchRSSMAdapter:
    def __init__(self, model):
        self.m = model

    @torch.no_grad()
    def encode(self, obs, mask, actions):
        t = lambda x: torch.as_tensor(x, dtype=torch.float32)
        return self.m.filter(t(obs), t(mask), t(actions)).numpy()

    def prior_step(self, z, a):
        if z.dim() == 1:                                     # unbatched (for jacrev)
            return self.m.F(z[None], a[None])[0]
        return self.m.F(z, a)

    def posterior_step(self, z, o, m, a):
        e = self.m.embed(o, m)
        return self.m.gru(torch.cat([e, a], -1), z)

    def decode(self, z):
        return self.m.dec(z)

    @torch.no_grad()
    def imagine(self, z, acts):
        """z (N, d) numpy, acts (N, K, da) numpy -> imagined states (N, K, d) numpy."""
        t = lambda x: torch.as_tensor(x, dtype=torch.float32)
        z = t(z); out = []
        for k in range(acts.shape[1]):
            z = self.prior_step(z, t(acts[:, k])); out.append(z)
        return torch.stack(out, 1).numpy()

    @torch.no_grad()
    def decode_np(self, Z):
        return self.decode(torch.as_tensor(Z, dtype=torch.float32)).numpy()

    def rollout_decoded(self, z, acts):
        return self.decode_np(self.imagine(z, acts))
