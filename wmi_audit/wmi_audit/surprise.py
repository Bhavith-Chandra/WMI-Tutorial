"""Trust/State: surprise decomposition (an adaptation of Kalman innovation diagnostics to learned latents).
Per-variable surprise = |readout(posterior) - readout(prior)| / scale, with one readout fitted on prior and posterior
states together. Shares use absolute values (mean |.| per variable divided by their sum); squared shares are
reported too, because the two conventions differ."""
import numpy as np


def surprise(post_readout, prior_readout, scale):
    return np.abs(post_readout - prior_readout) / np.asarray(scale, float)


def shares(S):
    """S: (n, k) per-variable surprise. Returns absolute-value shares and squared shares."""
    a = S.mean(0); q = (S ** 2).mean(0)
    return dict(abs_share=(a / a.sum()).tolist(), sq_share=(q / q.sum()).tolist(), mean=a.tolist(), rms=np.sqrt(q).tolist())


def leak_explained(S_signed):
    """How much of variable j's signed surprise is a linear leak of the others' (regression R^2 of column j on the
    rest). A high value means 'friction updates' may be projections of position/velocity updates."""
    out = []
    for j in range(S_signed.shape[1]):
        X = np.delete(S_signed, j, 1); y = S_signed[:, j]
        X1 = np.c_[X, np.ones(len(X))]; c = np.linalg.lstsq(X1, y, rcond=None)[0]
        out.append(float(1 - ((y - X1 @ c) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
    return out
