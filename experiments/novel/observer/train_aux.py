"""Train the positive-control PushBall world model with an auxiliary friction head (3 seeds), on the TRAIN split
only (mu in [0.5, 2]). Saves trained weights and the untrained twin (initial weights).
Usage: python train_aux.py [seeds...]   (env LAMBDA = weight of the friction loss, default 0.01)"""
import sys, os, time, json
sys.path.insert(0, 'wmi_audit')
import numpy as np, torch
from wmi_audit import pushball as P
from wmi_audit.novel.observer_models import AuxFrictionWM, pred_loss, MU_C, MU_S

OUT = 'experiments/out/novel_observer_models'
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(os.environ.get('THREADS', 1)))
ITERS, BATCH, LR = int(os.environ.get('ITERS', 3000)), 64, 2e-3
LAM = float(os.environ.get('LAMBDA', 0.01))


def main(seeds):
    data = P.load_data('experiments/out/data.npz')
    tr, va = data['train'], data['val']
    obs, mask, acts, mu = (P.to_t(tr[k]) for k in ('obs', 'mask', 'actions')), None, None, None
    obs, mask, acts = P.to_t(tr['obs']), P.to_t(tr['mask']), P.to_t(tr['actions'])
    mu = P.to_t(tr['states'][..., 4])
    vobs, vmask, vacts, vmu = P.to_t(va['obs']), P.to_t(va['mask']), P.to_t(va['actions']), P.to_t(va['states'][..., 4])
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        m = AuxFrictionWM(S=5.0)
        torch.save(m.state_dict(), f'{OUT}/aux_untrained_s{seed}.pt')
        opt = torch.optim.Adam(m.parameters(), lr=LR); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS)
        rng = np.random.default_rng(seed); log = []; t0 = time.time()
        for it in range(ITERS):
            idx = rng.integers(0, len(obs), BATCH)
            lp, h = pred_loss(m, obs[idx], mask[idx], acts[idx], span_rng=rng)
            la = (((m.mu_hat(h) - mu[idx]) / MU_S) ** 2).mean()
            loss = lp + LAM * la
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            if it % 500 == 0 or it == ITERS - 1:
                with torch.no_grad():
                    vl, vh = pred_loss(m, vobs, vmask, vacts)
                    vr2 = 1 - ((m.mu_hat(vh) - vmu)[:, 8:] ** 2).mean() / vmu[:, 8:].var()
                log.append(dict(seed=seed, iter=it, pred_mse=lp.item(), aux=la.item(), val_pred_mse=vl.item(),
                                val_mu_r2_t8=vr2.item(), time_s=time.time() - t0))
                print(log[-1], flush=True)
        torch.save(m.state_dict(), f'{OUT}/aux_trained_s{seed}.pt')
        json.dump(dict(lam=LAM, iters=ITERS, log=log), open(f'{OUT}/aux_log_s{seed}.json', 'w'), indent=1)


if __name__ == '__main__':
    main([int(s) for s in sys.argv[1:]] or [0, 1, 2])
