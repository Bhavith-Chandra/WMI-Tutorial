"""Group B, method 3: imagined conservation and dissipation audit ("Noether audit").

(i) Exact linear-quadratic case: the conserved quadratic forms of x' = A x are the null space of the Lyapunov-type
    operator L_A(M) = A^T M A - M on symmetric matrices; their number is a similarity invariant.
(ii) Data: per-window least-squares linear maps of decoded velocities, then (i) on the fitted map, with gates.
(iii) Trajectory search: the generalised eigenproblem min intra-trajectory / total variance over a feature library,
     with a constancy gate and a diversity gate (NGCG-style).
(iv) Horizon-resolved dissipation: per-step speed ratio |v_{k+1}| / |v_k| (world: 1 - mu h exactly).
"""
import numpy as np
from scipy.linalg import eigh


def sym_basis(n):
    """Orthonormal basis of symmetric n x n matrices (Frobenius inner product)."""
    B = []
    for i in range(n):
        for j in range(i, n):
            E = np.zeros((n, n))
            if i == j: E[i, i] = 1.0
            else: E[i, j] = E[j, i] = 1 / np.sqrt(2)
            B.append(E)
    return B


def lyapunov_operator(A):
    """Matrix of M -> A^T M A - M in the orthonormal symmetric basis."""
    n = len(A); Bs = sym_basis(n)
    return np.array([[np.sum(Ei * (A.T @ Ej @ A - Ej)) for Ej in Bs] for Ei in Bs]), Bs


def conserved_quadratics(A, tol=1e-9):
    """Returns (count, singular values ascending, list of conserved forms M normalised to unit Frobenius norm)."""
    Lm, Bs = lyapunov_operator(np.asarray(A, float))
    U, s, Vt = np.linalg.svd(Lm)
    order = np.argsort(s); s = s[order]; Vt = Vt[order]
    forms = [sum(c * E for c, E in zip(v, Bs)) for v, sv in zip(Vt, s) if sv <= tol]
    return int((s <= tol).sum()), s, forms


def has_definite_form(forms, n_samples=2000, seed=0):
    """True if some combination of the given symmetric forms is positive definite (energy-like invariant).
    Indefinite conserved forms (e.g. the hyperbolic invariant of a map with eigenvalues lambda, 1/lambda) do not
    count as conservation of an energy."""
    if not forms: return False
    if len(forms) == 1:
        ev = np.linalg.eigvalsh(forms[0]); return bool(ev.min() > 0 or ev.max() < 0)
    rng = np.random.default_rng(seed)
    for _ in range(n_samples):
        c = rng.normal(size=len(forms)); M = sum(ci * F for ci, F in zip(c, forms))
        if np.linalg.eigvalsh(M).min() > 0: return True
    return False


def pullback_form(Mz, T):
    """Form in coordinates s given the form in z = T s: M_s = T^T M_z T."""
    return T.T @ Mz @ T


def fit_linear_map(X, Y, w=None):
    """Least squares Y ~ X A^T (rows are samples). Returns A and R^2."""
    w = np.ones(len(X)) if w is None else w
    sw = np.sqrt(w)[:, None]
    At = np.linalg.lstsq(X * sw, Y * sw, rcond=None)[0]
    res = Y - X @ At; r2 = 1 - (w[:, None] * res ** 2).sum() / (w[:, None] * (Y - (w[:, None] * Y).sum(0) / w.sum()) ** 2).sum()
    return At.T, float(r2)


def window_velocity_audit(V, k0, k1, tol=0.02, speed_floor=1e-3, r2_min=0.98):
    """Per-episode audit of the velocity sector over window [k0, k1): fit v_{k+1} = A_e v_k, gate on excitation and fit,
    then the conserved-form count of A_e (smallest singular value of L_A below `tol`), the per-step energy decay of the
    least-dissipated form (largest |eig(A_e)|^2) and of kinetic energy. V (N, K, 2) velocities."""
    out = []
    for v in V:
        X, Y = v[k0:k1 - 1], v[k0 + 1:k1]
        sp = np.linalg.norm(X, axis=1)
        if sp.min() < speed_floor:
            out.append(dict(gated=False, reason='excitation')); continue
        Xs = X / sp.mean(); Ys = Y / sp.mean()
        A, r2 = fit_linear_map(Xs, Ys)
        if r2 < r2_min:
            out.append(dict(gated=False, reason='fit', r2=r2)); continue
        cnt, s, _ = conserved_quadratics(A, tol=tol)
        lam = np.abs(np.linalg.eigvals(A))
        ke = float(np.median((Y ** 2).sum(1) / (X ** 2).sum(1)))
        out.append(dict(gated=True, n_conserved=cnt, min_sv=float(s[0]), max_eig2=float(lam.max() ** 2), ke_ratio=ke, r2=r2))
    return out


def speed_ratio_by_horizon(P):
    """P (N, K+1, 2) positions (index 0 = start). Returns r (N, K-1): |v_{k+1}| / |v_k| with v_k = P_k - P_{k-1}."""
    V = np.diff(P, axis=1); sp = np.linalg.norm(V, axis=-1)
    return sp[:, 1:] / np.clip(sp[:, :-1], 1e-12, None)


def quad_features(X):
    """Quadratic monomials (x_i x_j, i <= j) of X (..., d)."""
    d = X.shape[-1]
    return np.stack([X[..., i] * X[..., j] for i in range(d) for j in range(i, d)], -1)


def invariant_search(F, const_tol=1e-6, diversity_min=0.1):
    """Generalised eigenproblem min_w intra-trajectory var / total var of w.F (F (N, K, q)); gates: constancy
    (ratio <= const_tol) and diversity (between-trajectory variance fraction >= diversity_min).
    Returns dict(ratios ascending, W columns, passed indices)."""
    Fc = F - F.mean(1, keepdims=True)
    Ci = np.einsum('nki,nkj->ij', Fc, Fc) / (F.shape[0] * F.shape[1])
    Ct = np.cov(F.reshape(-1, F.shape[-1]).T) + 1e-15 * np.eye(F.shape[-1])
    lam, W = eigh(Ci, Ct)
    passed = []
    for i, l in enumerate(lam):
        c = F @ W[:, i]
        div = c.mean(1).var() / (c.var() + 1e-300)
        if l <= const_tol and div >= diversity_min: passed.append(i)
    return dict(ratios=lam, W=W, passed=passed)


def pooled_velocity_audit(V, k0, k1, tol=0.02, speed_floor=1e-3, w=None, cond_min=0.1):
    """Velocity-sector audit over window [k0, k1), pooled over trajectories (a single coasting trajectory keeps its
    heading, so a per-trajectory 2 x 2 map is not identified). Each trajectory's pairs (v_k, v_{k+1}) are divided by its
    speed at k0 (a linear map is unchanged by per-trajectory scaling). Gates: excitation (speed >= floor in the whole
    window), identifiability (sigma_min/sigma_max of the pooled regressor >= cond_min), fit (R^2 reported).
    w: optional bootstrap weights per trajectory. Returns dict(count, min_sv, eig2 (descending), A, r2, n_used, ok)."""
    V = np.asarray(V, float); N = len(V)
    w = np.ones(N) if w is None else np.asarray(w, float)
    sp = np.linalg.norm(V[:, k0:k1], axis=-1)
    use = (sp.min(1) >= speed_floor) & (w > 0)
    if use.sum() < 3:
        return dict(ok=False, reason='excitation', n_used=int(use.sum()))
    X = (V[use, k0:k1 - 1] / sp[use, :1, None]).reshape(-1, 2); Y = (V[use, k0 + 1:k1] / sp[use, :1, None]).reshape(-1, 2)
    ww = np.repeat(w[use], k1 - k0 - 1)
    s = np.linalg.svd(X * np.sqrt(ww)[:, None], compute_uv=False)
    if s[-1] / s[0] < cond_min:
        return dict(ok=False, reason='identifiability', n_used=int(use.sum()))
    A, r2 = fit_linear_map(X, Y, ww)
    cnt, sv, forms = conserved_quadratics(A, tol=tol)
    eig2 = np.sort(np.abs(np.linalg.eigvals(A)) ** 2)[::-1]
    return dict(ok=True, count=cnt, definite=has_definite_form(forms), min_sv=float(sv[0]), eig2=eig2.tolist(), A=A.tolist(), r2=r2, n_used=int(use.sum()))
