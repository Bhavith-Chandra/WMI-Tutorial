"""Resolve the track-1 / track-2 disagreement on simulator-free innovation orthogonality in PushBall.
Track 1 (control_sysid.md) reported held-out R^2 0.08-0.11 of the model's one-step residual from the past;
track 2 (belief_filtering.md) reported ~0.00. We reproduce both protocols and vary one factor at a time:
feature set, row selection, CV split (episode-grouped vs random rows), episode set (600 vs 550 unflagged).
The decisive null control: the same protocol applied to the Bayes filter's innovation, which is orthogonal to
every function of the past by theorem; any R^2 > 0 there is an artefact of the protocol.
Writes out/novel_observer_conflict.json and .csv."""
import sys, json, csv, itertools
sys.path.insert(0, 'wmi_audit')
import numpy as np, torch
from wmi_audit import pushball as P
from wmi_audit.novel import observer_core as OC, observer_pushball as OP

torch.set_num_threads(1)
OUT = 'experiments/out'


def main():
    data = P.load_data(f'{OUT}/data.npz'); d_all = data['test']
    B_all = dict(np.load(f'{OUT}/belief_smc_test.npz')); flag = np.load(f'{OUT}/belief_smc_test_flag.npy')
    N, T = d_all['mask'].shape; ep, tt = OP.ep_grid(N, T)
    vis = d_all['mask'] < 0.5; pv = np.zeros_like(vis); pv[:, 1:] = vis[:, :-1]
    col = d_all['cols'].astype(bool)
    st = OP.strata(d_all, B_all)
    selections = {
        'S2_track2_visible_t>=8': (tt >= 8) & vis,
        'S1_track1_vis-vis_contact-free_t>=8': (tt >= 8) & vis & pv & ~col,
        'S1b_track1_vis-vis_contact-free_t>=2': (tt >= 2) & vis & pv & ~col,
        'S1c_vis-vis_t>=8 (contacts kept)': (tt >= 8) & vis & pv,
        'S0_clear (history_{t-1}-measurable)': st['clear'],
    }
    rows = []; KEY = {}; ACF = []
    W8 = OP.features_track2(d_all)
    for seed in (0, 1, 2):
        m = P.load_model('trained', seed, model_dir=OUT)
        h, hp, pred = OP.run_model(m, d_all)
        r_own = d_all['obs'] - pred
        e_b = d_all['obs'] - B_all['pred_m'][..., :2]
        F1 = OP.features_track1(d_all, r_own)
        F1b = OP.features_track1(d_all, e_b)       # same construction with lagged Bayes innovations
        hprev = np.zeros_like(h); hprev[:, 1:] = h[:, :-1]
        feats = {'T2_raw_window8': W8, 'T1_lagres+vel+prewhite+wall': F1,
                 'T1_minus_lagged_residuals': F1[..., 10:], 'T1+T2': np.concatenate([F1, W8], -1),
                 'own_latent_h_{t-1}+a_{t-1}': np.concatenate([hprev, np.roll(d_all['actions'], 1, 1)], -1)}
        for (sn, sel), (fn, Fe), eps_set, split in itertools.product(selections.items(), feats.items(), ('all600', 'unflagged550'), ('episode', 'random_rows')):
            if fn == 'own_latent_h_{t-1}+a_{t-1}' and (split == 'random_rows' or eps_set == 'all600'): continue
            s = sel.copy()
            if eps_set == 'unflagged550': s &= ~flag[:, None]
            X = Fe[s]; g = ep[s]
            r_m, _ = OC.grouped_cv_r2(X, r_own[s], g, random_rows=(split == 'random_rows'))
            Fb = F1b if fn.startswith('T1') and 'minus' not in fn else Fe
            if fn == 'T1+T2': Fb = np.concatenate([F1b, W8], -1)
            r_b, _ = OC.grouped_cv_r2(Fb[s], e_b[s], g, random_rows=(split == 'random_rows'))
            rows.append(dict(seed=seed, selection=sn, features=fn, episodes=eps_set, split=split, n_rows=int(s.sum()),
                             r2_model_x=float(r_m[0]), r2_model_y=float(r_m[1]), r2_bayes_x=float(r_b[0]), r2_bayes_y=float(r_b[1]),
                             resid_sd=float(r_own[s].std()), bayes_sd=float(e_b[s].std())))
            print(seed, sn, fn, eps_set, split, s.sum(), np.round(r_m, 3), 'bayes-null', np.round(r_b, 3), flush=True)
        # ---- key cells with episode-bootstrap intervals ----
        o = d_all['obs']; fdl = np.zeros_like(o); fdl[:, 1:] = o[:, 1:] - o[:, :-1]   # uses o_t: a time-t leak
        unf = ~flag[:, None]
        cells = {
            'track2_protocol: raw window, visible t>=8, unflagged': (W8, W8, selections['S2_track2_visible_t>=8'] & unf),
            'track1_protocol_leakfree: T1 features, vis-vis contact-free, all600': (F1, F1b, selections['S1_track1_vis-vis_contact-free_t>=8']),
            'recommended: T1 features, clear stratum, unflagged': (F1, F1b, selections['S0_clear (history_{t-1}-measurable)'] & unf),
            'recommended+window: T1+T2, clear stratum, unflagged': (np.concatenate([F1, W8], -1), np.concatenate([F1b, W8], -1), selections['S0_clear (history_{t-1}-measurable)'] & unf),
            'leak: T1 + (o_t - o_{t-1}), vis-vis contact-free, all600': (np.concatenate([F1, fdl], -1), np.concatenate([F1b, fdl], -1), selections['S1_track1_vis-vis_contact-free_t>=8']),
            'leak only: (o_t - o_{t-1}), vis-vis contact-free, all600': (fdl, fdl, selections['S1_track1_vis-vis_contact-free_t>=8']),
            'SMC failure check: T1 (Bayes lags), visible t>=8, all600': (F1, F1b, selections['S2_track2_visible_t>=8']),
        }
        for cn, (Xm, Xb, s) in cells.items():
            g = ep[s]
            rm, pm = OC.grouped_cv_r2(Xm[s], r_own[s], g); rb, pb = OC.grouped_cv_r2(Xb[s], e_b[s], g)
            ym, yb = r_own[s], e_b[s]
            lo, hi, dr = OC.boot(lambda w: np.r_[OC.r2(ym, pm, w).mean(), OC.r2(yb, pb, w).mean()], g, B=300, seed=seed)
            KEY.setdefault(cn, []).append(dict(seed=seed, n_rows=int(s.sum()), r2_model=rm.tolist(), r2_bayes=rb.tolist(),
                                               r2_model_mean=float(rm.mean()), r2_bayes_mean=float(rb.mean()),
                                               ci_model=[float(lo[0]), float(hi[0])], ci_bayes=[float(lo[1]), float(hi[1])], draws=dr))
            print('KEY', seed, cn, np.round(rm, 3), np.round(rb, 3), np.round(lo, 3), np.round(hi, 3), flush=True)
        # ---- residual autocorrelation (track-1 also reported it): consecutive rows of S1 within episodes ----
        s1 = selections['S1_track1_vis-vis_contact-free_t>=8']
        rr = np.where(s1[..., None], r_own, np.nan); rr = rr - np.nanmean(rr, (0, 1))
        acf = []
        for lag in range(1, 6):
            a, b = rr[:, lag:], rr[:, :-lag]; ok = ~np.isnan(a[..., 0]) & ~np.isnan(b[..., 0])
            acf.append([float(np.corrcoef(a[ok][:, c], b[ok][:, c])[0, 1]) for c in (0, 1)])
        ACF.append(dict(seed=seed, acf_lags1to5=acf, band=float(2 / np.sqrt(s1.sum()))))
        print('ACF', seed, np.round(acf, 3), flush=True)
    summ = {}
    for cn, lst in KEY.items():
        lo, hi = OC.hier_interval([x.pop('draws') for x in lst])
        summ[cn] = dict(per_seed=lst, mean_model=float(np.mean([x['r2_model_mean'] for x in lst])),
                        mean_bayes=float(np.mean([x['r2_bayes_mean'] for x in lst])),
                        hier_ci_model=[float(lo[0]), float(hi[0])], hier_ci_bayes=[float(lo[1]), float(hi[1])])
    json.dump(dict(key_cells=summ, acf=ACF), open(f'{OUT}/novel_observer_conflict_key.json', 'w'), indent=1)
    with open(f'{OUT}/novel_observer_conflict.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump(rows, open(f'{OUT}/novel_observer_conflict.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
