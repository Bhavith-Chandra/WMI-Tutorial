"""Group B ("The imagined system"), method 1: imagined realization audit.

Imagined Markov parameters  G_k(z) = d D(z_hat_{t+k}) / d a_t  (k = 1..K) of a world model's imagination, their block
Hankel matrix (imagined order), Ho-Kalman realization (imagined poles), cross-axis "false levers", the
Oymak-Ozay (arXiv:1806.05722v2, Thm 5.3) + Elsner (1985) perturbation bound, and the free-forced pole-consistency
sub-test. Linear-system helpers give exact oracle values.

Conventions: G is an array (K, p, m) with G[0] = G_1 = C B (first imagined step), p outputs, m inputs.
"""
import numpy as np
import torch


# ---------------------------------------------------------------- exact linear-system objects
def markov_lti(A, B, C, K):
    """Markov parameters G_k = C A^{k-1} B, k = 1..K, as (K, p, m)."""
    A = np.atleast_2d(A); B = np.atleast_2d(B); C = np.atleast_2d(C)
    out, X = [], B.copy()
    for _ in range(K):
        out.append(C @ X); X = A @ X
    return np.array(out)


def free_response_lti(A, C, x0, K):
    """Free output sequence y_k = C A^k x0, k = 0..K-1, as (K, p, 1) (a Hankel-realizable sequence)."""
    out, x = [], np.asarray(x0, float).reshape(-1, 1)
    for _ in range(K):
        out.append(C @ x); x = A @ x
    return np.array(out)


# ---------------------------------------------------------------- Hankel and Ho-Kalman
def block_hankel(G, r, s, shift=0):
    """r x s block Hankel with (i, j) block G_{i+j+1+shift} (0-based: G[i+j+shift]). Needs len(G) >= r+s-1+shift."""
    G = np.asarray(G)
    if G.ndim == 1: G = G[:, None, None]
    assert len(G) >= r + s - 1 + shift, 'not enough Markov parameters'
    return np.block([[G[i + j + shift] for j in range(s)] for i in range(r)])


def default_shape(K):
    """Hankel shape (r, s) using G_1..G_K for H_- and G_2..G_K for H_+ (r + s = K)."""
    r = K // 2; s = K - r
    return r, s


def hankel_svs(G, r=None, s=None, normalize=True):
    """Singular values of the r x s block Hankel H_- (imagined-order profile). Coordinate-free (Prop. 1)."""
    K = len(G)
    if r is None: r, s = default_shape(K)
    s = s if s is not None else r
    sv = np.linalg.svd(block_hankel(G, r, s), compute_uv=False)
    return sv / sv[0] if normalize and sv[0] > 0 else sv


def numerical_order(sv_normalized, tol):
    return int((np.asarray(sv_normalized) > tol).sum())


def ho_kalman(G, n, r=None, s=None, rel_tol=1e-12):
    """Ho-Kalman (Oymak & Ozay 2019, Alg. 1): H_- = G_{i+j+1}, H_+ = G_{i+j+2}; rank-n SVD of H_-;
    O = U S^{1/2}, Q = S^{1/2} V^T; C = first p rows of O, B = first m cols of Q, A = O^+ H_+ Q^+.
    Returns dict(A, B, C, sv (of H_-), L_minus, H_plus)."""
    G = np.asarray(G)
    if G.ndim == 1: G = G[:, None, None]
    K, p, m = G.shape
    if r is None: r, s = default_shape(K)
    s = s if s is not None else r
    Hm = block_hankel(G, r, s); Hp = block_hankel(G, r, s, shift=1)
    U, sv, Vt = np.linalg.svd(Hm)
    n = int(min(n, (sv > sv[0] * rel_tol).sum()))
    U, S, Vt = U[:, :n], sv[:n], Vt[:n]
    Sh = np.sqrt(S)
    O = U * Sh; Q = Sh[:, None] * Vt
    A = (U / Sh).T @ Hp @ (Vt.T / Sh)
    return dict(A=A, B=Q[:, :m], C=O[:p], sv=sv, L_minus=Hm, H_plus=Hp, n=n)


def poles(G, n, **kw):
    return np.linalg.eigvals(ho_kalman(G, n, **kw)['A'])


def dominant_pole(seq, order=2, rel_tol=1e-6):
    """Order-`order` Ho-Kalman on a SISO (or SIMO) sequence; returns (dominant pole, all poles). The dominant pole is
    the one of largest modulus. The order drops when sigma_i(H) < rel_tol * sigma_1(H) (a pure geometric sequence is
    order 1; finite-difference round-off would otherwise create a spurious second pole)."""
    lam = poles(np.asarray(seq, float).reshape(len(seq), -1, 1), order, rel_tol=rel_tol)
    i = int(np.argmax(np.abs(lam)))
    return lam[i], lam


# ---------------------------------------------------------------- perturbation bound (verified source)
def ho_kalman_A_bound(G_true, G_hat, n, r=None, s=None):
    """Oymak & Ozay (arXiv:1806.05722v2, Theorem 5.3): if ||L - L_hat|| <= sigma_n(L)/2 there is a unitary T with
        ||A_bar - T* A_hat T||_F <= 14 sqrt(n)/sigma_n(L) * ( sqrt(||L-L_hat||/sigma_n(L)) (||H+|| + ||H+ - H+_hat||)
                                                            + ||H+ - H+_hat|| ).
    Here L = H_- of the true Markov parameters (rank n) and L_hat the rank-n truncation of H_-(G_hat).
    Returns dict(valid, bound_A_F, plus the pieces)."""
    K = len(G_true)
    if r is None: r, s = default_shape(K)
    s = s if s is not None else r
    L = block_hankel(G_true, r, s); Hp = block_hankel(G_true, r, s, 1)
    Hm_hat = block_hankel(G_hat, r, s); Hp_hat = block_hankel(G_hat, r, s, 1)
    U, sv, Vt = np.linalg.svd(Hm_hat); L_hat = (U[:, :n] * sv[:n]) @ Vt[:n]
    sn = np.linalg.svd(L, compute_uv=False)[n - 1]
    dL = np.linalg.norm(L - L_hat, 2); dHp = np.linalg.norm(Hp - Hp_hat, 2); nHp = np.linalg.norm(Hp, 2)
    bound = 14 * np.sqrt(n) / sn * (np.sqrt(dL / sn) * (nHp + dHp) + dHp)
    return dict(valid=bool(dL <= sn / 2), bound_A_F=float(bound), sigma_n=float(sn), dL=float(dL), dHp=float(dHp))


def elsner_pole_bound(normA, normAhat, dA, n):
    """Elsner (1985): Hausdorff distance between spectra <= (||A|| + ||A_hat||)^{1-1/n} ||A - A_hat||^{1/n}."""
    return (normA + normAhat) ** (1 - 1 / n) * dA ** (1 / n)


def hausdorff(a, b):
    a = np.asarray(a); b = np.asarray(b)
    d = np.abs(a[:, None] - b[None, :])
    return float(max(d.min(1).max(), d.min(0).max()))


# ---------------------------------------------------------------- learned models (autodiff through imagination)
def imagined_markov(step, readout, h0, K, m, nominal=None, at=0, gain=1.0):
    """G[n, k, :, :] = d readout(h_{k+1}) / d a_{at}, k = 0..K-1, for a batch of starts h0 (N, H).
    step(h, a) -> h' is the imagination transition, readout(h) -> (N, p) the decoder. `nominal` (N, K, m) actions
    (zero by default); `gain` scales the action input (planted lesion). Exact reverse-mode derivatives."""
    N = h0.shape[0]
    a = torch.zeros(N, K, m) if nominal is None else torch.as_tensor(nominal, dtype=torch.float32).clone()
    a.requires_grad_(True)
    h = h0; ys = []
    for k in range(K):
        h = step(h, gain * a[:, k]); ys.append(readout(h))
    Y = torch.stack(ys, 1)                       # (N, K, p)
    p = Y.shape[-1]
    G = np.zeros((N, K, p, m))
    for k in range(K):
        for o in range(p):
            g, = torch.autograd.grad(Y[:, k, o].sum(), a, retain_graph=True)
            G[:, k, o, :] = g[:, at, :].numpy()
    if at > 0:  # outputs before the input time carry no response; re-index so that G[:,0] = first response
        G = np.concatenate([G[:, at:], np.zeros((N, at, p, m))], 1)
    return G, Y.detach().numpy()


def world_markov_fd(step_np, s0, K, m, readout_np, eps=1e-4):
    """Simulator Markov parameters by central differences (exact for a locally linear step). s0 (N, n)."""
    N = len(s0)
    def roll(a):
        s = s0.copy(); ys = []
        for k in range(K):
            s, _ = step_np(s, a[:, k]); ys.append(readout_np(s))
        return np.stack(ys, 1)
    G = None
    for j in range(m):
        a = np.zeros((N, K, m)); a[:, 0, j] = eps; yp = roll(a)
        a[:, 0, j] = -eps; ym = roll(a)
        d = (yp - ym) / (2 * eps)
        if G is None: G = np.zeros((N, K, d.shape[-1], m))
        G[:, :, :, j] = d
    return G


def pushball_markov_true(mu, K, dt=0.1):
    """Analytic PushBall position Markov parameters per axis: G_k = h^2 (1 - d^k) / (1 - d), d = 1 - mu h."""
    d = 1 - np.asarray(mu, float) * dt; k = np.arange(1, K + 1)
    return dt * dt * (1 - d[..., None] ** k) / (1 - d[..., None])


# ---------------------------------------------------------------- summaries used on PushBall
def realization_summary(G, dt=0.1, n_axis=2):
    """Per-start summary of a (K, 2, 2) imagined Markov sequence (PushBall layout: outputs = positions x, y;
    inputs = pushes x, y). Returns dict of scalars."""
    K = len(G)
    gx, gy = G[:, 0, 0], G[:, 1, 1]
    out = dict(g1=0.5 * (gx[0] + gy[0]) / dt ** 2, g1_x=gx[0] / dt ** 2, g1_y=gy[0] / dt ** 2)
    out['cross_axis'] = 0.5 * (abs(G[-1, 0, 1]) + abs(G[-1, 1, 0])) / (0.5 * (abs(gx[-1]) + abs(gy[-1])) + 1e-12)
    out['xy_norm_ratio'] = np.linalg.norm(gx) / (np.linalg.norm(gy) + 1e-12)
    sv = hankel_svs(G)
    for i in range(min(6, len(sv))): out[f'hsv{i + 1}'] = sv[i]
    # per-axis order-2 Ho-Kalman on the velocity Markov parameters f_k = G_k - G_{k-1} (the world's are h^2 d^{k-1}):
    # dominant pole = imagined friction pole of the action pathway, second pole = extra (delay) mode
    for ax, g in (('x', gx), ('y', gy)):
        f = np.diff(np.concatenate([[0.0], g]))
        dom, lam = dominant_pole(f, 2)
        out[f'pole_forced_{ax}'] = float(np.real(dom))
        out[f'pole2_forced_{ax}'] = float(np.real(lam[np.argmin(np.abs(lam))])) if len(lam) > 1 else 0.0
    out['mu_forced'] = float((1 - 0.5 * (out['pole_forced_x'] + out['pole_forced_y'])) / dt)
    return out
