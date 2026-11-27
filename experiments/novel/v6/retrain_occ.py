"""v6: retrain ONE PushBall world model with a modified occluder, to separate occlusion from wall proximity in the
x-y anisotropy test (expert review S4). Same states and actions as data.npz, fresh observation noise, unchanged
training code (experiments/code/train.py via novel/system/retrain.py: train()).
  python retrain_occ.py xoff  SEED  -> occluder band 0.20 <= x <= 0.30 (off-centre; band no longer at the table centre)
  python retrain_occ.py noocc SEED  -> no occluder at all (mask = 0 everywhere)
  python retrain_occ.py replica SEED -> the ORIGINAL data.npz unchanged (x-band, AR(1) actions, span 16): a same-pipeline
                                       replica of the Case A models, the control for every single-seed retrain
Outputs: out/v6_models/model_{tag}_s{seed}.pt, data_{tag}.npz, log_{tag}_s{seed}.json"""
import sys, os
sys.path.insert(0, 'experiments/code'); sys.path.insert(0, 'experiments/novel/system')
import numpy as np
import common as C
import train as TR
import retrain as RT

OUT = 'experiments/out/v6_models'
RT.OUT = OUT
BANDS = {'xoff': (0.20, 0.30), 'noocc': None}


def version(d, rng, band):
    st = d['states']
    if band is None:
        mask = np.zeros(st.shape[:2])
    else:
        mask = ((st[..., 0] >= band[0]) & (st[..., 0] <= band[1])).astype(np.float64)
    obs = (st[..., :2] + rng.normal(0, C.OBS_NOISE, st[..., :2].shape)) * (1 - mask[..., None])
    return dict(states=st, actions=d['actions'], obs=obs, mask=mask, cols=d['cols'])


if __name__ == '__main__':
    tag, seed = sys.argv[1], int(sys.argv[2])
    rng = np.random.default_rng(888 if tag == 'xoff' else 999); base = TR.load_data()
    if tag == 'replica':
        RT.train(tag, seed, base); raise SystemExit
    data = {k: version(base[k], rng, BANDS[tag]) for k in ['train', 'val', 'test', 'heldout']}
    np.savez_compressed(f'{OUT}/data_{tag}.npz', **{f'{k}_{kk}': vv for k, v in data.items() for kk, vv in v.items()})
    RT.train(tag, seed, data)
