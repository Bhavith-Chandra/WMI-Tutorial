"""Track-3 pilot, exact (closed form) on the linear spring-ball oracle (paper_v4/tools/lgcore.py).
State s=(q,p) = (position, velocity); A_of(mu); actions enter as B=[h^2, h] (as in spring_tech.py).
Checks, for candidate methods:
 M1 imagined conservation audit: conserved quadratic forms = null space of M -> A^T M A - M (symmetric M)
 M2 symmetry algebra of a linear action-conditioned model: {(G,g): G A = A G, G B = B g}; Noether link
 M3 spectral belief diff: eigenvalues / log det are gauge (similarity) invariant -> friction without a probe
Every model is evaluated in a random latent gauge z = T s (and with extra 'dead' latent dims) to check gauge invariance.
"""
import sys, json, numpy as np
sys.path.insert(0, 'paper/tools')
from lgcore import A_of, h
rng = np.random.default_rng(0)
B = np.array([[h * h], [h]])
out = {}

def sym_basis(n):
    E = []
    for i in range(n):
        for j in range(i, n):
            M = np.zeros((n, n)); M[i, j] = M[j, i] = 1.0; E.append(M)
    return E

def conserved_quadratics(A, tol=1e-9):
    """Return singular values of L(M)=A^T M A - M on symmetric M (normalised) and the null-space forms."""
    n = A.shape[0]; E = sym_basis(n)
    L = np.stack([(A.T @ M @ A - M).ravel() for M in E], 1)
    U, s, Vt = np.linalg.svd(L)
    forms = [sum(c * M for c, M in zip(v, E)) for v, sv in zip(Vt, list(s) + [0] * (len(E) - len(s))) if sv < tol]
    return s, forms, Vt

def best_quadratic_decay(A):
    """Smallest singular vector of L: the 'most conserved' quadratic; report its per-step relative change on random states."""
    s, forms, Vt = conserved_quadratics(A)
    n = A.shape[0]; E = sym_basis(n); M = sum(c * Mi for c, Mi in zip(Vt[-1], E))
    X = rng.normal(size=(2000, n)); e0 = np.einsum('bi,ij,bj->b', X, M, X); e1 = np.einsum('bi,ij,bj->b', X @ A.T, M, X @ A.T)
    return float(s[-1]), M, float(np.median(np.abs(e1 - e0) / (np.abs(e0) + 1e-12)))

def gauge(A, Bm, n_latent=2):
    """Random invertible gauge; if n_latent>2, embed with extra contracting dead dims (block diag 0.3 I)."""
    T = rng.normal(size=(2, 2)) + 2 * np.eye(2)
    Az = T @ A @ np.linalg.inv(T); Bz = T @ Bm
    if n_latent > 2:
        k = n_latent - 2; Q, _ = np.linalg.qr(rng.normal(size=(n_latent, n_latent)))
        Abig = np.zeros((n_latent, n_latent)); Abig[:2, :2] = Az; Abig[2:, 2:] = 0.3 * np.eye(k)
        Bbig = np.vstack([Bz, np.zeros((k, 1))])
        return Q @ Abig @ Q.T, Q @ Bbig, T, Q
    return Az, Bz, T, None

# ---------------- M1: conservation ----------------
m1 = {}
for name, mu in [('world_undamped', 0.0), ('world_damped', 1.0), ('model_mu0.5_on_undamped', 0.5), ('model_mu0_on_damped', 0.0)]:
    A = A_of(mu)
    s, forms, _ = conserved_quadratics(A)
    sm, Mbest, rel = best_quadratic_decay(A)
    Az, _, T, _ = gauge(A, B)
    sz, formsz, _ = conserved_quadratics(Az)
    rec = dict(mu=mu, n_conserved_quadratics=len(forms), smallest_sv=float(s[-1]), best_form_rel_change_per_step=rel,
               gauge_n_conserved=len(formsz), gauge_smallest_sv=float(sz[-1]))
    if forms:
        M = forms[0] / forms[0][0, 0]
        rec['form_normalised'] = M.round(6).tolist()   # expect [[1, -h/2],[-h/2, 1]] style modified energy for kappa=1
        if formsz:   # pull back latent form through the gauge: M_s = T^T M_z T should be proportional to M
            Ms = T.T @ formsz[0] @ T; Ms = Ms / Ms[0, 0]
            rec['gauge_pullback_matches'] = bool(np.allclose(Ms, M, atol=1e-6))
    m1[name] = rec
# energy drift of the TRUE modified energy under a mis-specified model (imagined conservation violation, per step)
A0 = A_of(0.0); _, f0, _ = conserved_quadratics(A0); M0 = f0[0]
for mu_hat in [0.0, 0.1, 0.5, 1.0]:
    X = rng.normal(size=(5000, 2)); Ah = A_of(mu_hat)
    e0 = np.einsum('bi,ij,bj->b', X, M0, X); e1 = np.einsum('bi,ij,bj->b', X @ Ah.T, M0, X @ Ah.T)
    m1[f'true_energy_drift_rate_model_mu{mu_hat}'] = float(np.mean(np.log(e1 / e0)))   # per-step log change; truth 0
out['M1_conservation'] = m1

# ---------------- M2: symmetry algebra ----------------
def symmetry_algebra(A, Bm, tol=1e-9):
    """Solve G A - A G = 0, G B - B g = 0 for (G (n x n), g (1x1)) -> null space dimension and basis."""
    n = A.shape[0]; m = Bm.shape[1]; nv = n * n + m * m
    rows = []
    for k in range(nv):
        v = np.zeros(nv); v[k] = 1; G = v[:n * n].reshape(n, n); g = v[n * n:].reshape(m, m)
        rows.append(np.r_[(G @ A - A @ G).ravel(), (G @ Bm - Bm @ g).ravel()])
    L = np.stack(rows, 1); U, s, Vt = np.linalg.svd(L)
    s_full = np.r_[s, np.zeros(nv - len(s))]
    null = [Vt[i] for i in range(nv) if s_full[i] < tol]
    return s_full, null

def is_sp2(G, tol=1e-8):  # symplectic (Hamiltonian) generator in 2D <=> traceless
    return abs(np.trace(G)) < tol

m2 = {}
for name, mu in [('undamped', 0.0), ('damped', 1.0)]:
    A = A_of(mu)
    s_nb, null_nb = symmetry_algebra(A, np.zeros((2, 1)))           # autonomous (no action): commutant
    s_b, null_b = symmetry_algebra(A, B)                              # action-coupled
    Gs = [v[:4].reshape(2, 2) for v in null_nb]
    # Noether: Hamiltonian generator in commutant AND map symplectic (det A = 1)
    # traceless member of span(null): solve for combination with zero trace
    tr = np.array([np.trace(G) for G in Gs]);
    if len(Gs) >= 2:
        c = np.array([tr[1], -tr[0]]); G0 = c[0] * Gs[0] + c[1] * Gs[1]
    else:
        G0 = Gs[0]
    Om = np.array([[0.0, 1.0], [-1.0, 0.0]])
    Mnoether = np.linalg.inv(Om) @ G0; Mnoether = 0.5 * (Mnoether + Mnoether.T)
    cons = np.abs(A.T @ Mnoether @ A - Mnoether).max() / np.abs(Mnoether).max()
    Az, Bz, T, Q = gauge(A, B, n_latent=4)
    s_z, null_z = symmetry_algebra(Az, np.zeros((4, 1)))
    m2[name] = dict(det_A=float(np.linalg.det(A)), dim_commutant=len(null_nb), dim_action_coupled=len(null_b),
                    sv_action_coupled=s_b.round(10).tolist(), hamiltonian_generator_conserves_its_form_relerr=float(cons),
                    dim_commutant_in_4d_latent_with_dead_dims=len(null_z))
out['M2_symmetry'] = m2

# ---------------- M3: spectral belief diff ----------------
m3 = {}
for mu_true in [0.5, 1.0, 2.0]:
    A = A_of(mu_true); Az, Bz, T, Q = gauge(A, B, n_latent=6)
    # DMD on latent trajectories (no actions), from random latent starts, with small observation noise on latents
    Z0 = rng.normal(size=(200, 6)); traj = [Z0]
    for _ in range(30): traj.append(traj[-1] @ Az.T)
    X = np.concatenate(traj[:-1]); Y = np.concatenate(traj[1:])
    Ahat = np.linalg.lstsq(X, Y, rcond=None)[0].T
    ev = np.linalg.eigvals(Ahat); ev = ev[np.argsort(-np.abs(ev))][:2]
    det_slow = float(np.prod(np.abs(ev)) ** 1)               # product of the two slowest modes = det of physical block
    m3[f'mu{mu_true}'] = dict(true_det=1 - mu_true * h, dmd_det_of_two_slowest=det_slow,
                              mu_from_det=(1 - det_slow) / h, true_eigs=np.linalg.eigvals(A).round(6).astype(str).tolist(),
                              dmd_eigs=ev.round(6).astype(str).tolist())
out['M3_spectral'] = m3
json.dump(out, open('experiments/out/track3_spring.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
