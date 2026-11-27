"""Case B: small causal transformer world model for PushBall (continuous inputs, next-step position prediction)."""
import os, sys, time, csv
import numpy as np, torch, torch.nn as nn
import common as C
from train import load_data

OUT = 'experiments/out'
torch.set_num_threads(int(os.environ.get('THREADS', 1)))
D, NH, NL, DFF = 64, 4, 2, 128
SCALE = 5.0
ITERS, BATCH, LR = int(os.environ.get('ITERS', 3000)), 64, 1e-3
SPAN_P, SPAN_MIN, SPAN_MAX = 0.5, 4, 16


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D); self.qkv = nn.Linear(D, 3 * D); self.o = nn.Linear(D, D)
        self.ln2 = nn.LayerNorm(D); self.mlp = nn.Sequential(nn.Linear(D, DFF), nn.GELU(), nn.Linear(DFF, D))


class TWM(nn.Module):
    """token_t = Emb([ (o_t-0.5)*S*(1-m_t), m_t, a_t ]) + pos_t ; output at t predicts o_{t+1}.
    Imagination / occlusion = tokens with m=1 and zero observation (same convention as the RSSM)."""
    def __init__(self, T=C.T_EP):
        super().__init__()
        self.inp = nn.Linear(5, D); self.pos = nn.Parameter(torch.randn(T + 32, D) * 0.02)
        self.layers = nn.ModuleList([Layer() for _ in range(NL)]); self.lnf = nn.LayerNorm(D)
        self.head = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, 2))
        self.register_buffer('causal', torch.tril(torch.ones(T + 32, T + 32)).bool())

    def forward(self, obs, mask, acts, head_scale=None, head_replace=None, patch=None, return_all=False):
        """head_scale: (NL,NH) multipliers on head outputs; head_replace: dict (l,h)->tensor (..,T,dh) to substitute;
        patch: dict (l,h)->(tensor (N,T,dh), posmask (N,T)) to overwrite head output at selected positions."""
        N, T, _ = obs.shape; dh = D // NH
        o = (obs - 0.5) * SCALE * (1 - mask[..., None])
        x = self.inp(torch.cat([o, mask[..., None], acts], -1)) + self.pos[:T]
        resid, attns, heads = [x], [], []
        for l, L in enumerate(self.layers):
            q, k, v = L.qkv(L.ln1(x)).split(D, -1)
            q = q.view(N, T, NH, dh).transpose(1, 2); k = k.view(N, T, NH, dh).transpose(1, 2); v = v.view(N, T, NH, dh).transpose(1, 2)
            att = (q @ k.transpose(-1, -2)) / dh ** 0.5
            att = att.masked_fill(~self.causal[:T, :T], float('-inf')).softmax(-1)
            hout = att @ v                                  # (N,NH,T,dh)
            if head_scale is not None: hout = hout * head_scale[l].view(1, NH, 1, 1)
            if head_replace:
                for (ll, hh), val in head_replace.items():
                    if ll == l: hout[:, hh] = val
            if patch:
                for (ll, hh), (val, pm) in patch.items():
                    if ll == l: hout[:, hh] = torch.where(pm[..., None], val, hout[:, hh])
            attns.append(att); heads.append(hout)
            x = x + L.o(hout.transpose(1, 2).reshape(N, T, D))
            x = x + L.mlp(L.ln2(x)); resid.append(x)
        pred = 0.5 + self.head(self.lnf(x)) / SCALE
        if return_all: return pred, resid, attns, heads
        return pred


def loss_fn(model, obs, mask, acts, rng=None):
    in_mask = mask.clone()
    if rng is not None:
        N, T = mask.shape
        for i in range(N):
            if rng.random() < SPAN_P:
                L = rng.integers(SPAN_MIN, SPAN_MAX + 1); s = rng.integers(4, T - L); in_mask[i, s:s + L] = 1.0
    pred = model(obs * (1 - in_mask[..., None]), in_mask, acts)[:, :-1]
    vis = 1 - mask[:, 1:]
    return ((((pred - obs[:, 1:]) ** 2).sum(-1)) * vis).sum() / vis.sum()


def train(seed):
    data = load_data(); torch.manual_seed(seed)
    model = TWM(); torch.save(model.state_dict(), f'{OUT}/tfm_untrained_s{seed}.pt')
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=ITERS, pct_start=0.05)
    tr, va = data['train'], data['val']; rng = np.random.default_rng(seed)
    obs, mask, acts = C.to_t(tr['obs']), C.to_t(tr['mask']), C.to_t(tr['actions'])
    vo, vm, vac = C.to_t(va['obs']), C.to_t(va['mask']), C.to_t(va['actions'])
    log = []; t0 = time.time()
    for it in range(ITERS):
        idx = rng.integers(0, len(obs), BATCH)
        loss = loss_fn(model, obs[idx], mask[idx], acts[idx], rng)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if it % 250 == 0 or it == ITERS - 1:
            with torch.no_grad(): vl = loss_fn(model, vo, vm, vac).item()
            log.append(dict(seed=seed, iter=it, train_mse=loss.item(), val_mse=vl, time_s=time.time() - t0)); print(log[-1], flush=True)
    torch.save(model.state_dict(), f'{OUT}/tfm_trained_s{seed}.pt')
    with open(f'{OUT}/tfm_train_log_{seed}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)


if __name__ == '__main__':
    for s in sys.argv[1:]: train(int(s))
