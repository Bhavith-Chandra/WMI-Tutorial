"""Revision 3 (REVIEW_R3 R2, R3).
R2: readout-to-readout growth rates (1/k) log sigma_i(W M W^+) at k=16 (model) vs (1/k) log sigma_i(M_true).
R3: DAS restart variance: 4 random restarts per seed (same models, same training pairs, same evaluation pairs per seed),
    corrected Delta-IIA at the first predicted step and the horizon-averaged summary, with a hierarchical bootstrap
    over seeds x restarts x base episodes.
Usage: python revision3.py   -> out/rev3.pkl, results.json['revision3'], rev3_*.csv
"""
import os, time, pickle, json, csv
import numpy as np, torch
from torch.func import jacrev, vmap
import common as C
from train import load_data
import analysis as A

OUT = A.OUT
torch.set_num_threads(int(os.environ.get('THREADS', 2)))
TAU, K, DT = A.TAU, A.K_ROLL, C.DT
SEEDS, N_RESTART, K_TRAIN = [0, 1, 2], 4, 8
VARS = A.VARS
t_start = time.time()
data = load_data(); tr, te = data['train'], data['test']; ntr = 1500
res = {'R2': {}, 'R3': {}}
store = {}

for seed in SEEDS:
    rng = np.random.default_rng(3000 + seed)
    models = A.load_models(seed); m = models['trained']
    Htr = A.filt(m, tr); Hte = A.filt(m, te)
    p = A.Ridge().fit(A.flat(Htr[:ntr]), A.flat(tr['states'][:ntr]), rng=np.random.default_rng(0))

    # ---------- R2 ----------
    t0 = A.T0; acts = te['actions'][:, t0:t0 + K]
    nocol = ~te['cols'][:, t0 + 1:t0 + 1 + K].any(1); idx = np.where(nocol)[0]
    W = p.W[:, :4].T                                       # 4x64 stacked readout (x,y,u,w)
    Wp = np.linalg.pinv(W)                                 # 64x4 minimal-norm lift
    hh = C.to_t(Hte[idx, t0]); aa = C.to_t(acts[idx])
    jf = vmap(jacrev(lambda x_, a_: m.F(x_[None], a_[None])[0]))
    M = torch.eye(64).expand(len(idx), 64, 64).clone()
    for k in range(K):
        J = jf(hh, aa[:, k])
        with torch.no_grad(): hh = m.F(hh, aa[:, k])
        M = J @ M
    Rm = W[None] @ M.numpy() @ Wp[None]                    # (n,4,4) readout-to-readout map
    lam_model = np.log(np.linalg.svd(Rm, compute_uv=False)) / K          # per step, per trajectory, sorted desc
    mus = te['states'][idx, 0, 4]; Mt = np.tile(np.eye(4), (len(idx), 1, 1))
    for k in range(K): Mt = A.A_true(mus) @ Mt
    lam_true = np.log(np.linalg.svd(Mt, compute_uv=False)) / K
    bl = []
    for _ in range(1000):
        s_ = rng.integers(0, len(idx), len(idx)); bl.append(lam_model[s_].mean(0))
    res['R2'][seed] = dict(n=int(len(idx)), model_per_step=lam_model.mean(0).tolist(), true_per_step=lam_true.mean(0).tolist(),
                           model_boot_ci95=[np.percentile(bl, 2.5, 0).tolist(), np.percentile(bl, 97.5, 0).tolist()])
    store[('R2', seed)] = lam_model

    # ---------- R3 ----------
    for var, ksub in [('vel', 2), ('mu', 1)]:
        b, s_, t_ = A.make_pairs(tr, 4000, rng); cf, fact, ac = A.cf_targets(tr, b, s_, t_, var)
        HB, HS, AA, CF = C.to_t(Htr[b, t_]), C.to_t(Htr[s_, t_]), C.to_t(ac[:, :K_TRAIN]), C.to_t(cf[:, :K_TRAIN])
        b2, s2, t2 = A.make_pairs(te, 3000, rng); cf2, fact2, ac2 = A.cf_targets(te, b2, s2, t2, var)
        inf = (np.linalg.norm(fact2 - cf2, axis=-1) > TAU).astype(float)
        with torch.no_grad():
            pr_null = m.dec(m.imagine(C.to_t(Hte[b2, t2]), C.to_t(ac2))).numpy()
        hit_null = (np.linalg.norm(pr_null - cf2, axis=-1) < TAU).astype(float)
        hit_fact = (np.linalg.norm(pr_null - fact2, axis=-1) < TAU).astype(float)
        restarts = []
        for r in range(N_RESTART):
            torch.manual_seed(10000 * seed + 100 * r + (0 if var == 'vel' else 1))
            rot = A.Rot(64); opt = torch.optim.Adam(rot.parameters(), lr=5e-3)
            g = torch.Generator().manual_seed(77 + r)
            for it in range(400):
                ii = torch.randint(0, len(HB), (256,), generator=g)
                loss = ((m.dec(m.imagine(rot(HB[ii], HS[ii], ksub), AA[ii])) - CF[ii]) ** 2).sum(-1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                pr = m.dec(m.imagine(rot(C.to_t(Hte[b2, t2]), C.to_t(Hte[s2, t2]), ksub), C.to_t(ac2))).numpy()
                torch.manual_seed(50000 + 1000 * seed + r)
                prr = m.dec(m.imagine(A.Rot(64)(C.to_t(Hte[b2, t2]), C.to_t(Hte[s2, t2]), ksub), C.to_t(ac2))).numpy()
            restarts.append(dict(das=(np.linalg.norm(pr - cf2, axis=-1) < TAU).astype(float),
                                 rand=(np.linalg.norm(prr - cf2, axis=-1) < TAU).astype(float), final_loss=float(loss.item())))
        store[('R3', seed, var)] = dict(b=b2, inf=inf, null=hit_null, fact=hit_fact, restarts=restarts)
    print('seed', seed, 'done', time.time() - t_start, flush=True)


def stat(d, rr, w):
    """corrected Delta-IIA per k and horizon-averaged summary for one restart with episode-row weights w."""
    W_ = w[:, None] * d['inf']; den = W_.sum(0) + 1e-12
    das = (W_ * rr['das']).sum(0) / den; nul = (W_ * d['null']).sum(0) / den; rnd = (W_ * rr['rand']).sum(0) / den
    dl = das - np.maximum(nul, rnd)
    hz = d['inf'].mean(0) >= 0.10; wk = W_.sum(0) * hz
    return dl, (dl * wk).sum() / wk.sum()


rng = np.random.default_rng(42)
rows = []
for var in ['vel', 'mu']:
    per = {}
    for seed in SEEDS:
        d = store[('R3', seed, var)]; one = np.ones(len(d['b']))
        per[seed] = [stat(d, rr, one) for rr in d['restarts']]
        for r, (dl, sm) in enumerate(per[seed]):
            rows.append(dict(variable=var, seed=seed, restart=r, delta_iia_k0=dl[0], delta_iia_k1=dl[1], summary=sm, final_train_loss=d['restarts'][r]['final_loss']))
    k0 = 0 if var == 'vel' else 1          # first index with informative pairs (mu has none at k=0)
    vals_k = np.array([[x[0][k0] for x in per[s]] for s in SEEDS]); vals_s = np.array([[x[1] for x in per[s]] for s in SEEDS])
    # hierarchical bootstrap: seeds -> restarts -> base episodes
    bk, bs = [], []
    for _ in range(1000):
        acc_k, acc_s = [], []
        for s in rng.choice(SEEDS, len(SEEDS)):
            d = store[('R3', s, var)]; uniq, inv = np.unique(d['b'], return_inverse=True)
            for r in rng.integers(0, N_RESTART, N_RESTART):
                cnt = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
                dl, sm = stat(d, d['restarts'][r], cnt[inv].astype(float)); acc_k.append(dl[k0]); acc_s.append(sm)
        bk.append(np.mean(acc_k)); bs.append(np.mean(acc_s))
    res['R3'][var] = dict(
        reported_index=k0, reported_step=f'{k0 + 1}-step prediction (index k={k0})',
        delta_iia_first=dict(mean=float(vals_k.mean()), per_seed_restarts=vals_k.round(4).tolist(),
                             sd_within_seed_across_restarts=float(vals_k.std(1, ddof=1).mean()), sd_across_seed_means=float(vals_k.mean(1).std(ddof=1)),
                             hier_boot_ci95=[float(np.percentile(bk, 2.5)), float(np.percentile(bk, 97.5))]),
        summary=dict(mean=float(vals_s.mean()), per_seed_restarts=vals_s.round(4).tolist(),
                     sd_within_seed_across_restarts=float(vals_s.std(1, ddof=1).mean()), sd_across_seed_means=float(vals_s.mean(1).std(ddof=1)),
                     hier_boot_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]))
# R2 aggregate
lm = np.array([res['R2'][s]['model_per_step'] for s in SEEDS]); lt = np.array([res['R2'][s]['true_per_step'] for s in SEEDS])
h = 4.303 * lm.std(0, ddof=1) / np.sqrt(3)
res['R2']['aggregate'] = dict(k=K, model_per_step_mean=lm.mean(0).round(4).tolist(), model_seed_ci95=[(lm.mean(0) - h).round(4).tolist(), (lm.mean(0) + h).round(4).tolist()],
                              model_boot_ci95_mean_of_seeds=np.mean([res['R2'][s]['model_boot_ci95'] for s in SEEDS], 0).round(4).tolist(),
                              model_per_s_mean=(lm.mean(0) / DT).round(3).tolist(),
                              true_per_step_mean=lt.mean(0).round(4).tolist(), true_per_s_mean=(lt.mean(0) / DT).round(3).tolist(),
                              note='rates sorted by singular value (descending); model uses sigma_i(W M W^+), W = 4x64 ridge readout (x,y,u,w), W^+ = pinv; true uses sigma_i(M_true)')
res['timing_s'] = time.time() - t_start
pickle.dump(dict(res=res), open(f'{OUT}/rev3.pkl', 'wb'))
with open(f'{OUT}/rev3_das_restarts.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(f'{OUT}/rev3_readout_rates.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['seed', 'n_traj', 'model_rate_per_step(sorted)', 'model_boot_ci95_lo', 'model_boot_ci95_hi', 'true_rate_per_step'])
    for s in SEEDS: w.writerow([s, res['R2'][s]['n'], np.round(res['R2'][s]['model_per_step'], 4).tolist(), np.round(res['R2'][s]['model_boot_ci95'][0], 4).tolist(), np.round(res['R2'][s]['model_boot_ci95'][1], 4).tolist(), np.round(res['R2'][s]['true_per_step'], 4).tolist()])
J = json.load(open(f'{OUT}/results.json')); J['revision3'] = json.loads(json.dumps(res, default=float)); json.dump(J, open(f'{OUT}/results.json', 'w'), indent=1)
print(json.dumps(res, default=float, indent=1)[:4000])
