"""Generate datasets and train the world model for 3 seeds (plus saving the untrained twin = initial weights)."""
import sys, time, json, os
import numpy as np, torch
import common as C

OUT = 'experiments/out'
torch.set_num_threads(int(os.environ.get('THREADS', 2)))

N_TRAIN, N_VAL, N_TEST, N_HO = 4000, 200, 600, 600
ITERS, BATCH, LR = int(os.environ.get('ITERS', 3000)), 64, float(os.environ.get('LR', 2e-3))
SCALE = float(os.environ.get('SCALE', 5.0))
SPAN_P, SPAN_MIN, SPAN_MAX = 0.5, 4, 16   # imagination-loss via random observation dropout spans


def make_data():
    rng = np.random.default_rng(12345)
    data = dict(train=C.gen_episodes(rng, N_TRAIN, C.MU_TRAIN), val=C.gen_episodes(rng, N_VAL, C.MU_TRAIN),
                test=C.gen_episodes(rng, N_TEST, C.MU_TRAIN), heldout=C.gen_episodes(rng, N_HO, C.MU_HELDOUT))
    np.savez_compressed(f'{OUT}/data.npz', **{f'{k}_{kk}': vv for k, v in data.items() for kk, vv in v.items()})
    return data


def load_data():
    z = np.load(f'{OUT}/data.npz')
    data = {}
    for key in z.files:
        split, name = key.split('_', 1)
        data.setdefault(split, {})[name] = z[key]
    return data


def pred_loss(model, obs, mask, acts, span_rng=None):
    """Next-step prediction loss. Input mask may include extra random spans (imagination training)."""
    in_mask = mask.clone()
    if span_rng is not None:
        N, T = mask.shape
        for i in range(N):
            if span_rng.random() < SPAN_P:
                L = span_rng.integers(SPAN_MIN, SPAN_MAX + 1); s = span_rng.integers(4, T - L)
                in_mask[i, s:s + L] = 1.0
    in_obs = obs * (1 - in_mask[..., None])
    h = model.filter(in_obs, in_mask, acts)                     # h_0..h_{T-1}
    N, T, H = h.shape
    hp = model.F(h[:, :-1].reshape(-1, H), acts[:, :-1].reshape(-1, 2))   # prior for t+1
    pred = model.dec(hp).reshape(N, T - 1, 2)
    tgt = obs[:, 1:]; vis = 1 - mask[:, 1:]                      # loss only where true obs is visible
    err = ((pred - tgt) ** 2).sum(-1)
    return (err * vis).sum() / vis.sum()


def train_seed(seed, data):
    torch.manual_seed(seed); np.random.seed(seed)
    model = C.WorldModel(S=SCALE)
    torch.save(model.state_dict(), f'{OUT}/model_untrained_s{seed}.pt')
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS)
    tr = data['train']; rng = np.random.default_rng(seed)
    obs, mask, acts = C.to_t(tr['obs']), C.to_t(tr['mask']), C.to_t(tr['actions'])
    va = data['val']; vobs, vmask, vacts = C.to_t(va['obs']), C.to_t(va['mask']), C.to_t(va['actions'])
    log = []; t0 = time.time()
    for it in range(ITERS):
        idx = rng.integers(0, len(obs), BATCH)
        loss = pred_loss(model, obs[idx], mask[idx], acts[idx], span_rng=rng)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if it % 250 == 0 or it == ITERS - 1:
            with torch.no_grad():
                vl = pred_loss(model, vobs, vmask, vacts).item()
            log.append(dict(seed=seed, iter=it, train_mse=loss.item(), val_mse=vl, time_s=time.time() - t0))
            print(log[-1], flush=True)
    torch.save(model.state_dict(), f'{OUT}/model_trained_s{seed}.pt')
    return log


if __name__ == '__main__':
    data = load_data() if os.path.exists(f'{OUT}/data.npz') and os.environ.get('REGEN', '0') == '0' else make_data()
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    logs = []
    for s in seeds:
        logs += train_seed(s, data)
    import csv
    with open(f'{OUT}/train_log_' + '_'.join(map(str, seeds)) + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(logs[0].keys())); w.writeheader(); w.writerows(logs)
