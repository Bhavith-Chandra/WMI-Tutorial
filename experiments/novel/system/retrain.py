"""Retrain ONE extra PushBall world model for a Group-B decisive test, with the unchanged training code
(experiments/code/train.py: pred_loss, same architecture, ITERS=3000, BATCH=64, LR=2e-3, SCALE=5).
Existing models and data.npz are NOT touched; outputs go to out/novel_system_models/.

  python retrain.py white  SEED   -> actions in the TRAINING data are white noise N(0,1) per component (flat spectrum),
                                     same stationary variance as the AR(1) process; everything else identical.
  python retrain.py yband  SEED   -> occluder rotated by 90 degrees: band 0.45 <= y <= 0.55 instead of x (same states and
                                     actions as data.npz, observations re-noised); everything else identical.
  python retrain.py span40 SEED   -> original AR(1) training data (data.npz), imagination spans up to 40 steps
                                     (SPAN_MAX 16 -> 40); everything else identical.
"""
import sys, os, time, json
sys.path.insert(0, 'experiments/code')
import numpy as np, torch
import common as C
import train as TR

OUT = 'experiments/out/novel_system_models'
torch.set_num_threads(int(os.environ.get('THREADS', 1)))


def gen_episodes_white(rng, n, mu_range, T=C.T_EP):
    """Copy of common.gen_episodes with iid N(0, ACT_SIGMA^2) actions (flat action spectrum)."""
    s = np.zeros((n, 5))
    s[:, 0:2] = rng.uniform(0.1, 0.9, (n, 2))
    s[:, 2:4] = rng.normal(0, C.V0_STD, (n, 2))
    s[:, 4] = rng.uniform(*mu_range, n)
    acts = rng.normal(0, C.ACT_SIGMA, (n, T, 2))
    states = [s]; cols = [np.zeros(n, bool)]
    for t in range(T - 1):
        s, c = C.step_np(s, acts[:, t]); states.append(s); cols.append(c)
    states = np.stack(states, 1); cols = np.stack(cols, 1)
    mask = ((states[..., 0] >= C.OCC_BAND[0]) & (states[..., 0] <= C.OCC_BAND[1])).astype(np.float64)
    obs = states[..., :2] + rng.normal(0, C.OBS_NOISE, (n, T, 2))
    obs = obs * (1 - mask[..., None])
    return dict(states=states, actions=acts, obs=obs, mask=mask, cols=cols)


def yband_version(d, rng):
    """Same trajectories, occluder band moved from x to y (fresh observation noise)."""
    st = d['states']; mask = ((st[..., 1] >= C.OCC_BAND[0]) & (st[..., 1] <= C.OCC_BAND[1])).astype(np.float64)
    obs = (st[..., :2] + rng.normal(0, C.OBS_NOISE, st[..., :2].shape)) * (1 - mask[..., None])
    return dict(states=st, actions=d['actions'], obs=obs, mask=mask, cols=d['cols'])


def train(tag, seed, data):
    torch.manual_seed(seed); np.random.seed(seed)
    model = C.WorldModel(S=TR.SCALE)
    torch.save(model.state_dict(), f'{OUT}/model_{tag}_untrained_s{seed}.pt')
    opt = torch.optim.Adam(model.parameters(), lr=TR.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TR.ITERS)
    tr = data['train']; rng = np.random.default_rng(seed)
    obs, mask, acts = C.to_t(tr['obs']), C.to_t(tr['mask']), C.to_t(tr['actions'])
    va = data['val']; vobs, vmask, vacts = C.to_t(va['obs']), C.to_t(va['mask']), C.to_t(va['actions'])
    log = []; t0 = time.time()
    for it in range(TR.ITERS):
        idx = rng.integers(0, len(obs), TR.BATCH)
        loss = TR.pred_loss(model, obs[idx], mask[idx], acts[idx], span_rng=rng)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if it % 250 == 0 or it == TR.ITERS - 1:
            with torch.no_grad():
                vl = TR.pred_loss(model, vobs, vmask, vacts).item()
            log.append(dict(tag=tag, seed=seed, iter=it, train_mse=loss.item(), val_mse=vl, time_s=time.time() - t0,
                            span_max=TR.SPAN_MAX))
            print(log[-1], flush=True)
    torch.save(model.state_dict(), f'{OUT}/model_{tag}_s{seed}.pt')
    json.dump(log, open(f'{OUT}/log_{tag}_s{seed}.json', 'w'), indent=1)


if __name__ == '__main__':
    tag, seed = sys.argv[1], int(sys.argv[2])
    if tag == 'white':
        rng = np.random.default_rng(54321)
        data = dict(train=gen_episodes_white(rng, TR.N_TRAIN, C.MU_TRAIN), val=gen_episodes_white(rng, TR.N_VAL, C.MU_TRAIN),
                    test=gen_episodes_white(rng, TR.N_TEST, C.MU_TRAIN))
        np.savez_compressed(f'{OUT}/data_white.npz', **{f'{k}_{kk}': vv for k, v in data.items() for kk, vv in v.items()})
    elif tag == 'yband':
        rng = np.random.default_rng(777); base = TR.load_data()
        data = {k: yband_version(base[k], rng) for k in ['train', 'val', 'test', 'heldout']}
        np.savez_compressed(f'{OUT}/data_yband.npz', **{f'{k}_{kk}': vv for k, v in data.items() for kk, vv in v.items()})
    elif tag == 'span40':
        TR.SPAN_MAX = 40
        data = TR.load_data()
    else:
        raise SystemExit('tag must be white or span40')
    train(tag, seed, data)
