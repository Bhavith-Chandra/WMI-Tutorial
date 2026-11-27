"""Group B, method 2: imagined frequency response (Bode audit) with the excitation-coverage (Ljung bias) prediction.

Probe: a_j = amp * sin(omega j) on one input axis (j = 0..K-1), minus the zero-action rollout; output = per-step
displacement Delta_k = y_k - y_{k-1} (k = 1..K, y_0 = 0). The finite-window estimate H_K(omega) is the least-squares
fundamental of Delta_k over k in [burn, K) (regressors cos, sin, 1) divided by the input phasor -i*amp.
For an LTI system with velocity Markov parameters f_l it is a fixed linear functional of (f_l), and it tends to the
DTFT  H(e^{i omega}) = sum_l f_l e^{-i omega l}  as burn -> infinity. The same estimator is applied to model and world.
"""
import numpy as np


def sine_actions(N, K, omega, amp, axis, m=2, phase=0.0):
    a = np.zeros((N, K, m)); a[:, :, axis] = amp * np.sin(omega * np.arange(K) + phase); return a


def fit_fundamental(x, omega, burn):
    """x (..., K) indexed k = 1..K. Returns complex c with x_k ~ Re(c e^{i omega k}) + const on k >= burn."""
    K = x.shape[-1]; k = np.arange(1, K + 1)[burn - 1:]
    X = np.stack([np.cos(omega * k), np.sin(omega * k), np.ones_like(k, dtype=float)], 1)
    coef = np.linalg.lstsq(X, np.moveaxis(x[..., burn - 1:], -1, 0).reshape(len(k), -1), rcond=None)[0]
    al, be = coef[0], coef[1]
    return (al - 1j * be).reshape(x.shape[:-1])


def frf_from_response(resp, omega, amp, burn):
    """resp (..., K): output response to the sine probe (zero-action rollout already subtracted), positions.
    Returns the finite-window FRF of the per-step displacement."""
    d = np.diff(np.concatenate([np.zeros(resp.shape[:-1] + (1,)), resp], -1), axis=-1)
    return fit_fundamental(d, omega, burn) / (-1j * amp)


def frf_lti_dtft(f, omega):
    """DTFT of velocity Markov parameters f (K,) -> sum_l f_l e^{-i omega l}, l = 1..K."""
    l = np.arange(1, len(f) + 1); return np.sum(np.asarray(f) * np.exp(-1j * omega * l))


def frf_lti_exact(A, B, C, omega):
    z = np.exp(1j * omega); return (C @ np.linalg.solve(z * np.eye(len(A)) - A, B))[0, 0]


def frf_window_lti(f, omega, amp, K, burn):
    """Exact value of the finite-window estimator for an LTI system with velocity Markov params f (length >= K)."""
    j = np.arange(K); a = amp * np.sin(omega * j)
    d = np.array([sum(f[k - 1 - jj] * a[jj] for jj in range(k)) for k in range(1, K + 1)])  # Delta_k = sum f_{k-j} a_j
    return fit_fundamental(d, omega, burn) / (-1j * amp)


def pushball_velocity_markov(mu, K, dt=0.1):
    d = 1 - np.asarray(mu, float) * dt; l = np.arange(1, K + 1)
    return dt * dt * d[..., None] ** (l - 1)


def pushball_frf_exact(mu, omega, dt=0.1):
    d = 1 - np.asarray(mu, float) * dt; e = np.exp(-1j * omega)
    return dt * dt * e / (1 - d * e)


def ar1_spectrum(omega, rho, normalize=True):
    """Spectrum of a_t = rho a_{t-1} + sqrt(1-rho^2) e_t (unit stationary variance); normalised to its DC value."""
    s = (1 - rho ** 2) / np.abs(1 - rho * np.exp(-1j * np.asarray(omega))) ** 2
    return s / ((1 - rho ** 2) / (1 - rho) ** 2) if normalize else s


# ---------------------------------------------------------------- the Ljung prediction, exact in the linear case
def ar1_autocov(L, rho):
    return rho ** np.arange(L)


def fir_limit_fit(g0, L, rho, n_lags=400):
    """Limit (N -> inf) least-squares FIR(L) fit of y_t = sum_l g0_l u_{t-l} (noise-free, l = 1..) under a unit-variance
    AR(1) input with coefficient rho (rho = 0: white). Closed form theta* = R^{-1} r. By Parseval theta* minimises
    int |G0 - G_theta|^2 Phi_u d omega (the frequency-weighted bias formula of prediction-error methods, Ljung 1999 ch. 8)."""
    g0 = np.asarray(g0, float)[:n_lags]; acov = rho ** np.arange(n_lags + L + 1)
    R = np.array([[acov[abs(i - j)] for j in range(L)] for i in range(L)])
    r = np.array([sum(g0[l] * acov[abs(i - l)] for l in range(len(g0))) for i in range(L)])
    return np.linalg.solve(R, r)


def fir_fit_time_domain(g0, L, rho, N, rng):
    """Same fit by ordinary least squares on N simulated samples (checks the closed form)."""
    g0 = np.asarray(g0, float)
    e = rng.normal(size=N + len(g0)); u = np.zeros_like(e)
    for t in range(1, len(e)): u[t] = rho * u[t - 1] + np.sqrt(1 - rho ** 2) * e[t]
    y = np.convolve(u, np.concatenate([[0.0], g0]))[:len(u)]
    X = np.stack([np.roll(u, l) for l in range(1, L + 1)], 1)[len(g0):]
    return np.linalg.lstsq(X, y[len(g0):], rcond=None)[0]


def weighted_error_by_band(g0, theta, rho, bands, n_grid=2048):
    """Mean |G0 - G_theta|^2 within frequency bands (list of (lo, hi)), and the band's input power."""
    w = np.linspace(1e-3, np.pi, n_grid)
    G0 = np.array([frf_lti_dtft(g0, x) for x in w]); Gt = np.array([frf_lti_dtft(theta, x) for x in w])
    err = np.abs(G0 - Gt) ** 2; phi = ar1_spectrum(w, rho, normalize=False)
    return [dict(lo=lo, hi=hi, err=float(err[(w >= lo) & (w < hi)].mean()), power=float(phi[(w >= lo) & (w < hi)].mean()))
            for lo, hi in bands]
