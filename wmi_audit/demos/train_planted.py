"""Retrain one B1 planted model (identical recipe to experiments/code/v5_planted.py and to the v4 RSSM training:
Adam lr 5e-3, cosine, 3000 iterations, batch 64, grad clip 1, 50% of episodes get a 4-16 step masked span).
Usage: python train_planted.py VARIANT SEED  -> models/planted/{trained,untrained}_VARIANT_sSEED.pt"""
import os, sys, json, time
import numpy as np, torch
import ctx as X
from wmi_audit import pushball as PB

SPAN_P, SPAN_MIN, SPAN_MAX, ITERS, BATCH, LR = 0.5, 4, 16, 3000, 64, 5e-3


def pred_loss(model, obs, mask, acts, span_rng=None):
    in_mask = mask.clone()
    if span_rng is not None:
        N, T = mask.shape
        for i in range(N):
            if span_rng.random() < SPAN_P:
                L = span_rng.integers(SPAN_MIN, SPAN_MAX + 1); s = span_rng.integers(4, T - L); in_mask[i, s:s + L] = 1.0
    h = model.filter(obs * (1 - in_mask[..., None]), in_mask, acts); N, T, H = h.shape
    pred = model.dec(model.F(h[:, :-1].reshape(-1, H), acts[:, :-1].reshape(-1, 2))).reshape(N, T - 1, 2)
    vis = 1 - mask[:, 1:]
    return ((((pred - obs[:, 1:, :2]) ** 2).sum(-1)) * vis).sum() / vis.sum()


def main(variant, seed):
    out = os.path.join(PB.MODEL_DIR, 'planted'); os.makedirs(out, exist_ok=True)
    D = X.data(); tr, va = D['train'], D['val']
    torch.manual_seed(seed); np.random.seed(seed)
    model = PB.PlantedWM(variant); torch.save(model.state_dict(), f'{out}/untrained_{variant}_s{seed}.pt')
    opt = torch.optim.Adam(model.parameters(), lr=LR); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS)
    rng = np.random.default_rng(seed)
    obs, mask, acts = PB.to_t(PB.planted_obs(tr, variant, 'train')), PB.to_t(tr['mask']), PB.to_t(tr['actions'])
    vobs, vmask, vacts = PB.to_t(PB.planted_obs(va, variant, 'val')), PB.to_t(va['mask']), PB.to_t(va['actions'])
    log = []; t0 = time.time()
    for it in range(ITERS):
        idx = rng.integers(0, len(obs), BATCH)
        loss = pred_loss(model, obs[idx], mask[idx], acts[idx], span_rng=rng)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if it % 250 == 0 or it == ITERS - 1:
            with torch.no_grad(): vl = pred_loss(model, vobs, vmask, vacts).item()
            log.append(dict(variant=variant, seed=seed, iter=it, train_mse=loss.item(), val_mse=vl, time_s=time.time() - t0)); print(log[-1], flush=True)
    torch.save(model.state_dict(), f'{out}/trained_{variant}_s{seed}.pt'); json.dump(log, open(f'{out}/log_{variant}_s{seed}.json', 'w'))


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
