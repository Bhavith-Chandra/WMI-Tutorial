"""v6 (expert review S3): one nonlinear friction law gives different free and forced poles.
World: PushBall-like ball without walls and with a single speed-dependent (quadratic) drag law,
    q' = q - h c q |q| + h a,   p' = p + h q'.
There is ONE physical law, yet the free (coasting) decay and the forced (Jacobian / push-response) decay differ:
free ratio q'/q = 1 - h c |q|, Jacobian of the step d q'/d q = 1 - 2 h c |q| (along the direction of motion).
We run the paper's own estimators (wmi_audit.novel.system_realization: autodiff Markov parameters on a zero-action
nominal path, order-2 Ho-Kalman on the displacement Markov parameters = forced pole; order-2 Ho-Kalman on the
displacement of zero-action rollout = free pole; K = 12, h = 0.1) and report mu_forced, mu_free.
Writes experiments/out/v6_freeforced_nonlinear.json"""
import sys, json
sys.path.insert(0, 'wmi_audit')
import numpy as np, torch
from wmi_audit.novel import system_realization as R

torch.set_default_dtype(torch.float64)
H, K = 0.1, 12


def make_step(c, law):
    def step(z, a):
        p, q = z[:, :2], z[:, 2:4]
        sp = torch.linalg.norm(q, dim=1, keepdim=True)
        drag = c * q * sp if law == 'quadratic' else c * q   # 'linear' = PushBall's law (the LTI control)
        q = q - H * drag + H * a
        return torch.cat([p + H * q, q], 1)
    return step


def free_pole(Y0, floor=0.004):
    v = np.diff(Y0, axis=1); out = []
    for i in range(len(v)):
        ps = [np.real(R.dominant_pole(v[i, :, ax], 2)[0]) for ax in range(2) if abs(v[i, 0, ax]) >= floor]
        out.append(np.mean(ps) if ps else np.nan)
    return np.array(out)


def run(c, speed, law, n=64, seed=0, along_x=False):
    rng = np.random.default_rng(seed); ang = rng.uniform(0, 2 * np.pi, n) if not along_x else np.zeros(n)
    z0 = torch.tensor(np.c_[np.full(n, 0.5), np.full(n, 0.5), speed * np.cos(ang), speed * np.sin(ang)])
    step = make_step(c, law)
    G, Y0 = R.imagined_markov(step, lambda z: z[:, :2], z0, K, 2)
    summ = [R.realization_summary(G[i]) for i in range(n)]
    mu_forced = np.array([s['mu_forced'] for s in summ])
    mu_forced_along = np.array([(1 - s['pole_forced_x']) / H for s in summ])   # push along the motion (x)
    mu_forced_across = np.array([(1 - s['pole_forced_y']) / H for s in summ])
    mu_free = (1 - free_pole(np.concatenate([z0[:, None, :2].numpy(), Y0], 1)[:, 1:])) / H
    q = z0[:, 2:].numpy(); first_free_ratio = 1 - H * c * speed if law == 'quadratic' else 1 - H * c
    return dict(c=c, speed=speed, law=law, first_step_free_ratio=float(first_free_ratio),
                first_step_jacobian_ratio_along_motion=float(1 - 2 * H * c * speed) if law == 'quadratic' else float(1 - H * c),
                mu_forced_median=float(np.median(mu_forced)), mu_free_median=float(np.nanmedian(mu_free)),
                forced_minus_free=float(np.median(mu_forced) - np.nanmedian(mu_free)), along_x=along_x,
                mu_forced_along_motion=float(np.median(mu_forced_along)) if along_x else None,
                mu_forced_across_motion=float(np.median(mu_forced_across)) if along_x else None)


if __name__ == '__main__':
    out = dict(description=__doc__, cases=[])
    for law, c, sp, ax in [('linear', 1.28, 0.78, False), ('linear', 1.28, 0.78, True), ('quadratic', 1.0, 0.78, False),
                           ('quadratic', 1.0, 0.78, True), ('quadratic', 2.0, 0.5, False)]:
        r = run(c, sp, law, along_x=ax); out['cases'].append(r); print(r)
    json.dump(out, open('experiments/out/v6_freeforced_nonlinear.json', 'w'), indent=1)
