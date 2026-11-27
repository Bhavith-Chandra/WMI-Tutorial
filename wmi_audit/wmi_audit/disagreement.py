"""Trust without a simulator: cross-seed (or cross-checkpoint) disagreement and its use as an error detector."""
import itertools
import numpy as np
from .stats import auroc, tpr_at_fpr


def pairwise_disagreement(trajs):
    """trajs: (S, N, K, D) imagined trajectories of S models on the same inputs -> (N, K) mean pairwise distance."""
    S = trajs.shape[0]
    return np.mean([np.linalg.norm(trajs[i] - trajs[j], axis=-1) for i, j in itertools.combinations(range(S), 2)], 0)


def detector_report(score, error, top_frac=0.25, fprs=(0.01, 0.05, 0.1)):
    """Treat the top `top_frac` per-episode errors as positives; AUROC and detection rate at fixed false-alarm rates."""
    lab = error > np.quantile(error, 1 - top_frac)
    return dict(auroc=auroc(lab, score), **{f'tpr_at_fpr_{f}': tpr_at_fpr(lab, score, f) for f in fprs})
