"""Case B follow-up: matched activation patching (valid design).
base   = occluded test episode (unchanged)
source = same episode, both occluded, but the LAST VISIBLE observation before the first occlusion run (t>=8) is shifted by +0.05 in y
Effect E_q = pred_src(q) - pred_base(q) at the occluded query positions q of that run.
Fraction recovered by a patch P: sum_q (pred_P - pred_base) . E / sum_q E . E   (1 = whole effect moved, 0 = none).
Patches: (a) each head's output at the occluded query positions; (b) path patching: head h in layer 1 computed on base residual
except K,V at the last-visible position taken from the source (only the path l -> head -> q); (c) residual stream at the
last-visible position at the input of layer 0 (sanity, should be ~1) and of layer 1; (d) controls: top head patched at random
non-query positions; random-head path patching = the other heads.
Usage: python case_b_patch.py -> out/caseB_patch.pkl"""
import os, pickle, numpy as np, torch
import common as C
from train import load_data
import tfm
from case_b import load

OUT = 'experiments/out'
torch.set_num_threads(2)
NL, NH, D = tfm.NL, tfm.NH, tfm.D; dh = D // NH


def forward(m, obs, mask, acts, resid_patch=None, head_patch=None, kv_patch=None):
    """resid_patch: (layer_in, src_resid_list, posmask)  -> replace residual entering layer `layer_in` at posmask
    head_patch: dict l -> (h, src_heads (N,NH,T,dh), posmask) ; kv_patch: (l, h, src_k, src_v, posmask_kv) (K,V of head h at posmask_kv from source)"""
    N, T, _ = obs.shape
    o = (obs - 0.5) * tfm.SCALE * (1 - mask[..., None])
    x = m.inp(torch.cat([o, mask[..., None], acts], -1)) + m.pos[:T]
    cache = {'resid': [], 'heads': [], 'k': [], 'v': []}
    for l, L in enumerate(m.layers):
        if resid_patch is not None and resid_patch[0] == l:
            x = torch.where(resid_patch[2][..., None], resid_patch[1][l], x)
        cache['resid'].append(x)
        q, k, v = L.qkv(L.ln1(x)).split(D, -1)
        q = q.view(N, T, NH, dh).transpose(1, 2); k = k.view(N, T, NH, dh).transpose(1, 2); v = v.view(N, T, NH, dh).transpose(1, 2)
        cache['k'].append(k); cache['v'].append(v)
        if kv_patch is not None and kv_patch[0] == l:
            _, hh, sk, sv, pm = kv_patch
            k = k.clone(); v = v.clone()
            k[:, hh] = torch.where(pm[..., None], sk[:, hh], k[:, hh]); v[:, hh] = torch.where(pm[..., None], sv[:, hh], v[:, hh])
        att = ((q @ k.transpose(-1, -2)) / dh ** 0.5).masked_fill(~m.causal[:T, :T], float('-inf')).softmax(-1)
        hout = att @ v
        if head_patch is not None and l in head_patch:
            hh, sh, pm = head_patch[l]; hout = hout.clone()
            pmb = pm[:, None, :, None] if isinstance(hh, slice) else pm[..., None]
            hout[:, hh] = torch.where(pmb, sh[:, hh], hout[:, hh])
        cache['heads'].append(hout)
        x = x + L.o(hout.transpose(1, 2).reshape(N, T, D)); x = x + L.mlp(L.ln2(x))
    return 0.5 + m.head(m.lnf(x)) / tfm.SCALE, cache


def main():
    data = load_data(); te = data['test']; res = {}
    mk = te['mask']; N, T = mk.shape
    # choose, per episode, the first occlusion run starting at t>=8
    rows = []
    for i in range(N):
        for t in range(8, T):
            if mk[i, t] > .5 and mk[i, t - 1] < .5:
                e = t
                while e < T - 1 and mk[i, e + 1] > .5: e += 1
                rows.append((i, t - 1, t, e)); break                 # (episode, last visible l, run start, run end)
    rows = np.array(rows); idx = rows[:, 0]
    obs, msk, act = te['obs'][idx].copy(), te['mask'][idx], te['actions'][idx]
    src_obs = obs.copy(); src_obs[np.arange(len(idx)), rows[:, 1], 1] += 0.05
    qmask = np.zeros_like(msk, bool)
    for j, (i, l, s, e) in enumerate(rows): qmask[j, s:e + 1] = True       # occluded queries of the run
    lmask = np.zeros_like(msk, bool); lmask[np.arange(len(idx)), rows[:, 1]] = True
    rng = np.random.default_rng(0)
    rpos = np.zeros_like(msk, bool)                                     # random-position control: same count, non-query positions after l
    for j, (i, l, s, e) in enumerate(rows):
        cand = np.setdiff1d(np.arange(l, T), np.arange(s, e + 1)); rpos[j, rng.choice(cand, min(e - s + 1, len(cand)), replace=False)] = True
    t_ = lambda a: C.to_t(a); Q = torch.as_tensor(qmask); Lm = torch.as_tensor(lmask); Rp = torch.as_tensor(rpos)
    for seed in [0, 1, 2]:
        m = load(seed, 'trained'); r = {'n_episodes': int(len(idx)), 'n_query_positions': int(qmask.sum())}
        with torch.no_grad():
            pb, cb = forward(m, t_(obs), t_(msk), t_(act)); ps, cs = forward(m, t_(src_obs), t_(msk), t_(act))
            E = (ps - pb)[Q]; EE = (E * E).sum()
            frac = lambda p: float((((p - pb)[Q]) * E).sum() / EE)
            r['effect_norm_mean'] = float(E.norm(dim=-1).mean()); r['shift_applied'] = 0.05
            for l in range(NL):
                r[f'resid_patch_at_last_visible/layer_in{l}'] = frac(forward(m, t_(obs), t_(msk), t_(act), resid_patch=(l, cs['resid'], Lm))[0])
            for l in range(NL):
                for h in range(NH):
                    r[f'head_out_patch_at_queries/L{l}H{h}'] = frac(forward(m, t_(obs), t_(msk), t_(act), head_patch={l: (h, cs['heads'][l], Q)})[0])
                    r[f'path_patch_kv_from_last_visible/L{l}H{h}'] = frac(forward(m, t_(obs), t_(msk), t_(act), kv_patch=(l, h, cs['k'][l], cs['v'][l], Lm))[0])
                    r[f'control_head_out_patch_random_positions/L{l}H{h}'] = frac(forward(m, t_(obs), t_(msk), t_(act), head_patch={l: (h, cs['heads'][l], Rp)})[0])
            # all heads of layer 1 jointly (output patch at queries)
            pp = pb
            hp = cs['heads'][1]
            r['head_out_patch_at_queries/L1_all'] = frac(forward(m, t_(obs), t_(msk), t_(act), head_patch={1: (slice(None), hp, Q)})[0])
            # top head by B2 attention score
            B = pickle.load(open(f'{OUT}/caseB_seed{seed}.pkl', 'rb'))['B2_attention']['trained']
            hd = [f'L{l}H{h}' for l in range(NL) for h in range(NH)]
            top = hd[int(np.argmax([B[k]['occluded_query_att_to_last_visible'] for k in hd]))]
            r['top_attention_head'] = top
            r['top_head/head_out_patch'] = r[f'head_out_patch_at_queries/{top}']
            r['top_head/path_patch'] = r[f'path_patch_kv_from_last_visible/{top}']
            r['top_head/random_position_control'] = r[f'control_head_out_patch_random_positions/{top}']
            others = [k for k in hd if k != top and k.startswith('L1')]
            r['other_L1_heads/path_patch_mean'] = float(np.mean([r[f'path_patch_kv_from_last_visible/{k}'] for k in others]))
            r['other_L1_heads/head_out_patch_mean'] = float(np.mean([r[f'head_out_patch_at_queries/{k}'] for k in others]))
        r = {k: v for k, v in r.items() if v is not None}
        res[seed] = r; print(seed, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if 'top' in k or 'resid' in k or 'other' in k or 'all' in k or 'effect' in k}, flush=True)
    pickle.dump(res, open(f'{OUT}/caseB_patch.pkl', 'wb'))


if __name__ == '__main__':
    main()
