"""Law: metamorphic tests in imagination. A relation is (transform inputs, map predictions back); the violation is
the distance between the mapped-back prediction and the original prediction, compared with a noise floor obtained by
re-sampling the observation noise. Declare the relation's validity (domain gate) before running it: e.g. mirror
symmetry needs a symmetric occluder/map, and is wrong for driving unless traffic handedness is mirrored too."""
import numpy as np


def violation(predict, inputs, transform, inverse_out):
    """predict(inputs) -> (N, K, D) decoded imagined trajectories. transform(inputs) -> inputs'.
    inverse_out(pred') -> pred' mapped back to the original frame. Returns (N, K) distances."""
    base = predict(inputs)
    return np.linalg.norm(inverse_out(predict(transform(inputs))) - base, axis=-1), base


def noise_floor(predict, inputs, resample, rng, n_rep=1):
    """Distance caused only by re-drawing observation noise: resample(inputs, rng) -> inputs with fresh noise."""
    base = predict(inputs)
    return np.mean([np.linalg.norm(predict(resample(inputs, rng)) - base, axis=-1) for _ in range(n_rep)], 0)


def declared_rule(v_by_k, floor_by_k, k, factor=2.0):
    """Default declared rule: a relation is violated at horizon k if mean violation > factor x mean noise floor."""
    return bool(v_by_k[k] > factor * floor_by_k[k])
