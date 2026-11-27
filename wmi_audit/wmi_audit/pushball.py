"""PushBall environment, data generator and world models (vendored verbatim from experiments/code/common.py,
plus the v5 planted variants from experiments/code/v5_planted.py and the dataset generator from train.py)."""
import os
import numpy as np
import torch
import torch.nn as nn

# ---------------- Environment constants ----------------
DT = 0.1             # integration step (s)  [changed from 0.05 after pilot, see README]
T_EP = 64            # episode length (steps)
OBS_NOISE = 0.005    # std of Gaussian noise on observed position [changed from 0.01 after pilot]
OCC_BAND = (0.45, 0.55)  # occluder band in x
MU_TRAIN = (0.5, 2.0)
MU_HELDOUT = (2.5, 3.5)
ACT_RHO = 0.9        # AR(1) coefficient of the action process
ACT_SIGMA = 1.0      # stationary std of each action component
V0_STD = 0.5         # std of initial velocity components


def step_np(s, a, dt=DT):
    """One step of PushBall. s: (...,5) [x,y,u,w,mu], a: (...,2). Returns s_next and collision flag."""
    x, y, u, w, mu = [s[..., i] for i in range(5)]
    damp = 1.0 - mu * dt
    u = damp * u + a[..., 0] * dt
    w = damp * w + a[..., 1] * dt
    x = x + u * dt
    y = y + w * dt
    col = np.zeros_like(x, dtype=bool)
    # elastic reflection (loop handles rare multiple reflections)
    for _ in range(3):
        lo = x < 0; hi = x > 1
        x = np.where(lo, -x, x); x = np.where(hi, 2 - x, x); u = np.where(lo | hi, -u, u); col |= lo | hi
        lo = y < 0; hi = y > 1
        y = np.where(lo, -y, y); y = np.where(hi, 2 - y, y); w = np.where(lo | hi, -w, w); col |= lo | hi
    return np.stack([x, y, u, w, mu], -1), col


def rollout_np(s0, actions):
    """s0 (N,5), actions (N,K,2) -> states (N,K,5) = s_1..s_K (noise free), collisions (N,K)."""
    out, cols = [], []
    s = s0.copy()
    for k in range(actions.shape[1]):
        s, c = step_np(s, actions[:, k])
        out.append(s); cols.append(c)
    return np.stack(out, 1), np.stack(cols, 1)


def gen_actions(rng, n, T):
    a = np.zeros((n, T, 2))
    a[:, 0] = rng.normal(0, ACT_SIGMA, (n, 2))
    for t in range(1, T):
        a[:, t] = ACT_RHO * a[:, t - 1] + np.sqrt(1 - ACT_RHO ** 2) * ACT_SIGMA * rng.normal(size=(n, 2))
    return a


def gen_episodes(rng, n, mu_range, T=T_EP):
    """Returns dict with states (n,T,5) s_0..s_{T-1}, actions (n,T,2) a_t applied at s_t,
    obs (n,T,2), mask (n,T) (1 = occluded), collisions (n,T) (collision on the step into s_t)."""
    s = np.zeros((n, 5))
    s[:, 0:2] = rng.uniform(0.1, 0.9, (n, 2))
    s[:, 2:4] = rng.normal(0, V0_STD, (n, 2))
    s[:, 4] = rng.uniform(*mu_range, n)
    acts = gen_actions(rng, n, T)
    states = [s]; cols = [np.zeros(n, bool)]
    for t in range(T - 1):
        s, c = step_np(s, acts[:, t]); states.append(s); cols.append(c)
    states = np.stack(states, 1); cols = np.stack(cols, 1)
    mask = ((states[..., 0] >= OCC_BAND[0]) & (states[..., 0] <= OCC_BAND[1])).astype(np.float64)
    obs = states[..., :2] + rng.normal(0, OBS_NOISE, (n, T, 2))
    obs = obs * (1 - mask[..., None])
    return dict(states=states, actions=acts, obs=obs, mask=mask, cols=cols)


# ---------------- World model ----------------
class WorldModel(nn.Module):
    """Deterministic Dreamer-style recurrent world model.
    h_t = GRU(h_{t-1}, [enc(o_t, m_t), a_{t-1}])         (filtering / posterior step)
    F(h, a) = GRU(h, [enc(0, m=1), a])                    (transition used for imagination = 'no observation')
    D(h) -> position decoded from a (prior/imagined) state.
    Next-step prediction:  o_hat_{t+1} = D(F(h_t, a_t)).
    """
    def __init__(self, H=64, E=32, S=1.0):
        super().__init__()
        self.H = H; self.S = S   # S: input/output position scaling (pos_in = (pos-0.5)*S)
        self.enc = nn.Sequential(nn.Linear(3, E), nn.ELU(), nn.Linear(E, E), nn.ELU())
        self.gru = nn.GRUCell(E + 2, H)
        self.dec_net = nn.Sequential(nn.Linear(H, 64), nn.ELU(), nn.Linear(64, 2))
        self.h0 = nn.Parameter(torch.zeros(H))

    def embed(self, obs, mask):
        o = (obs - 0.5) * self.S * (1 - mask[..., None])
        return self.enc(torch.cat([o, mask[..., None]], -1))

    def dec(self, h):
        return 0.5 + self.dec_net(h) / self.S

    def empty_embed(self, n):
        z = torch.zeros(n, 2); m = torch.ones(n)
        return self.embed(z, m)

    def F(self, h, a):
        return self.gru(torch.cat([self.empty_embed(h.shape[0]), a], -1), h)

    def filter(self, obs, mask, actions):
        """obs (N,T,2), mask (N,T), actions (N,T,2). Returns filtered states h_0..h_{T-1} (N,T,H)."""
        N, T, _ = obs.shape
        e = self.embed(obs, mask)
        h = self.h0.expand(N, -1)
        a_prev = torch.zeros(N, 2)
        hs = []
        for t in range(T):
            h = self.gru(torch.cat([e[:, t], a_prev], -1), h)
            hs.append(h); a_prev = actions[:, t]
        return torch.stack(hs, 1)

    def imagine(self, h, actions):
        """h (N,H), actions (N,K,2) -> imagined states (N,K,H) for times t0+1..t0+K."""
        out = []
        for k in range(actions.shape[1]):
            h = self.F(h, actions[:, k]); out.append(h)
        return torch.stack(out, 1)


def to_t(x):
    return torch.as_tensor(x, dtype=torch.float32)


def r2(y, yhat):
    """Per-column R^2 (1 - SSE/SST)."""
    y = np.asarray(y); yhat = np.asarray(yhat)
    if y.ndim == 1: y = y[:, None]; yhat = yhat[:, None]
    sse = ((y - yhat) ** 2).sum(0); sst = ((y - y.mean(0)) ** 2).sum(0)
    return 1 - sse / sst


# ---------------- datasets (identical to experiments/code/train.py make_data, seed 12345) ----------------
N_TRAIN, N_VAL, N_TEST, N_HO = 4000, 200, 600, 600


def make_data():
    rng = np.random.default_rng(12345)
    return dict(train=gen_episodes(rng, N_TRAIN, MU_TRAIN), val=gen_episodes(rng, N_VAL, MU_TRAIN),
                test=gen_episodes(rng, N_TEST, MU_TRAIN), heldout=gen_episodes(rng, N_HO, MU_HELDOUT))


def load_data(path=None):
    """Load data.npz if present (path or $WMI_DATA), else regenerate deterministically and cache it."""
    path = path or os.environ.get('WMI_DATA', os.path.join(os.path.dirname(__file__), '..', 'models', 'data.npz'))
    if os.path.exists(path):
        z = np.load(path); data = {}
        for key in z.files:
            split, name = key.split('_', 1); data.setdefault(split, {})[name] = z[key]
        return data
    data = make_data()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **{f'{k}_{kk}': vv for k, v in data.items() for kk, vv in v.items()})
    return data


# ---------------- v5 planted positive-control variants ----------------
EXTRA = {'mu_input': 1, 'vel_obs': 2}
VEL_NOISE = 0.02


class PlantedWM(WorldModel):
    """WorldModel whose observation has extra channels: mu_input -> (mu-1.25)*2; vel_obs -> 2*(u,w)+noise.
    Extra channels are zeroed on masked steps, so imagination must carry them in the latent."""
    def __init__(self, variant, H=64, E=32, S=5.0):
        super().__init__(H=H, E=E, S=S)
        self.variant = variant; self.n_extra = EXTRA[variant]
        self.enc = nn.Sequential(nn.Linear(3 + self.n_extra, E), nn.ELU(), nn.Linear(E, E), nn.ELU())

    def embed(self, obs, mask):
        pos = (obs[..., :2] - 0.5) * self.S
        x = torch.cat([pos, obs[..., 2:]], -1) * (1 - mask[..., None])
        return self.enc(torch.cat([x, mask[..., None]], -1))

    def empty_embed(self, n):
        return self.embed(torch.zeros(n, 2 + self.n_extra), torch.ones(n))


def obs_seed(variant, split):
    return {'train': 101, 'val': 102, 'test': 103, 'heldout': 104}[split] + (0 if variant == 'mu_input' else 1000)


def planted_obs(d, variant, split):
    """Full observation (N,T,2+extra) for a planted variant, with the fixed per-split noise seed."""
    rng = np.random.default_rng(obs_seed(variant, split))
    if variant == 'mu_input':
        x = (d['states'][..., 4:5] - 1.25) * 2.0
    else:
        x = d['states'][..., 2:4] * 2.0 + rng.normal(0, VEL_NOISE * 2.0, d['states'][..., 2:4].shape)
    return np.concatenate([d['obs'], x * (1 - d['mask'][..., None])], -1)


MODEL_DIR = os.environ.get('WMI_MODELS', os.path.join(os.path.dirname(__file__), '..', 'models'))


def load_model(kind='trained', seed=0, variant=None, model_dir=None):
    """kind in {trained, untrained}; variant None = the Case A PushBall RSSM, else a planted variant."""
    d = model_dir or MODEL_DIR
    if variant is None:
        m = WorldModel(S=5.0); f = f'{d}/model_{kind}_s{seed}.pt'
    else:
        m = PlantedWM(variant); f = f'{d}/planted/{kind}_{variant}_s{seed}.pt'
    m.load_state_dict(torch.load(f)); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m
