"""v5 B1: planted positive-control world models (new small models; the existing PushBall models are untouched).

Two variants of the PushBall RSSM, same architecture / loss / optimiser / iterations as code/train.py, that are
*designed* to need friction:
  mu_input : the observation carries a friction channel (mu - 1.25) * 2 at every visible step (zeroed when the
             step is masked, exactly like position). Imagination (= masked input) must carry mu in the latent.
  vel_obs  : the observation carries the velocity (u, w) * 2 plus N(0, 0.02^2) noise (zeroed when masked). Friction
             is then identifiable from two consecutive velocities, so the model can *learn* to infer it.
Training data: the same out/data.npz train split (4000 episodes). The held-out friction split is never touched here.
Usage: python v5_planted.py VARIANT SEED   -> out/v5_planted/{trained,untrained}_{VARIANT}_s{SEED}.pt + log
"""
import os, sys, time, json
import numpy as np, torch, torch.nn as nn
import common as C
from train import load_data, SPAN_P, SPAN_MIN, SPAN_MAX

OUT = 'experiments/out/v5_planted'
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(os.environ.get('THREADS', 1)))
ITERS, BATCH, LR, SCALE = 3000, 64, 5e-3, 5.0
VEL_NOISE = 0.02
EXTRA = {'mu_input': 1, 'vel_obs': 2}


class PlantedWM(C.WorldModel):
    """Same as common.WorldModel but the observation has extra channels (obs is (N,T,2+extra))."""
    def __init__(self, variant, H=64, E=32, S=SCALE):
        super().__init__(H=H, E=E, S=S)
        self.variant = variant; self.n_extra = EXTRA[variant]
        self.enc = nn.Sequential(nn.Linear(3 + self.n_extra, E), nn.ELU(), nn.Linear(E, E), nn.ELU())

    def embed(self, obs, mask):
        pos = (obs[..., :2] - 0.5) * self.S
        x = torch.cat([pos, obs[..., 2:]], -1) * (1 - mask[..., None])
        return self.enc(torch.cat([x, mask[..., None]], -1))

    def empty_embed(self, n):
        return self.embed(torch.zeros(n, 2 + self.n_extra), torch.ones(n))


def extra_channels(d, variant, rng):
    """Returns (N,T,extra) extra observation channels, zeroed on masked steps."""
    if variant == 'mu_input':
        x = (d['states'][..., 4:5] - 1.25) * 2.0
    else:
        x = d['states'][..., 2:4] * 2.0 + rng.normal(0, VEL_NOISE * 2.0, d['states'][..., 2:4].shape)
    return x * (1 - d['mask'][..., None])


def full_obs(d, variant, rng):
    return np.concatenate([d['obs'], extra_channels(d, variant, rng)], -1)


def pred_loss(model, obs, mask, acts, span_rng=None):
    in_mask = mask.clone()
    if span_rng is not None:
        N, T = mask.shape
        for i in range(N):
            if span_rng.random() < SPAN_P:
                L = span_rng.integers(SPAN_MIN, SPAN_MAX + 1); s = span_rng.integers(4, T - L)
                in_mask[i, s:s + L] = 1.0
    in_obs = obs * (1 - in_mask[..., None])
    h = model.filter(in_obs, in_mask, acts)
    N, T, H = h.shape
    hp = model.F(h[:, :-1].reshape(-1, H), acts[:, :-1].reshape(-1, 2))
    pred = model.dec(hp).reshape(N, T - 1, 2)
    tgt = obs[:, 1:, :2]; vis = 1 - mask[:, 1:]
    err = ((pred - tgt) ** 2).sum(-1)
    return (err * vis).sum() / vis.sum()


def obs_seed(variant, split):
    # fixed rng for the velocity-observation noise, per split (same for every model seed)
    return {'train': 101, 'val': 102, 'test': 103, 'heldout': 104}[split] + (0 if variant == 'mu_input' else 1000)


def load_planted(variant, seed):
    out = {}
    for kind in ['trained', 'untrained']:
        m = PlantedWM(variant); m.load_state_dict(torch.load(f'{OUT}/{kind}_{variant}_s{seed}.pt')); m.eval()
        for p in m.parameters(): p.requires_grad_(False)
        out[kind] = m
    return out


def main(variant, seed):
    data = load_data(); tr, va = data['train'], data['val']
    torch.manual_seed(seed); np.random.seed(seed)
    model = PlantedWM(variant)
    torch.save(model.state_dict(), f'{OUT}/untrained_{variant}_s{seed}.pt')
    opt = torch.optim.Adam(model.parameters(), lr=LR); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS)
    rng = np.random.default_rng(seed)
    obs = C.to_t(full_obs(tr, variant, np.random.default_rng(obs_seed(variant, 'train'))))
    mask, acts = C.to_t(tr['mask']), C.to_t(tr['actions'])
    vobs = C.to_t(full_obs(va, variant, np.random.default_rng(obs_seed(variant, 'val')))); vmask, vacts = C.to_t(va['mask']), C.to_t(va['actions'])
    log = []; t0 = time.time()
    for it in range(ITERS):
        idx = rng.integers(0, len(obs), BATCH)
        loss = pred_loss(model, obs[idx], mask[idx], acts[idx], span_rng=rng)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if it % 250 == 0 or it == ITERS - 1:
            with torch.no_grad(): vl = pred_loss(model, vobs, vmask, vacts).item()
            log.append(dict(variant=variant, seed=seed, iter=it, train_mse=loss.item(), val_mse=vl, time_s=time.time() - t0)); print(log[-1], flush=True)
    torch.save(model.state_dict(), f'{OUT}/trained_{variant}_s{seed}.pt')
    json.dump(log, open(f'{OUT}/log_{variant}_s{seed}.json', 'w'))


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
