"""Ideal-observer VoE on the spring-ball oracle (exact). Violation: unexplained velocity jump delta at t0.
Lawful control: the same jump produced by a logged action (a = delta/h). Surprise = innovation signature
seen by a Kalman filter that uses the model's (A_hat, B_hat). d'^2 = sum_k r_k^T S^-1 r_k over K steps
(GLR detectability of a known-shape signature in white innovations)."""
import sys, json, numpy as np
sys.path.insert(0, 'paper/tools')
from lgcore import A_of, Q_of, C, kalman, h
mu, sw, sv = 1.0, 0.1, 0.02
A = A_of(mu); Q = Q_of(sw); R = np.array([[sv ** 2]]); B = np.array([[h * h], [h]])
def signature(A_true, B_true, A_m, B_m, jump, act, K=10):
    """Mean innovation sequence (deterministic part) when the true system gets a velocity jump 'jump' plus action 'act'
    at t0, and the filter uses (A_m,B_m) with the logged action. Filter gain from the model's steady state."""
    P, S_, Kg = kalman(A_m, Q, R); Sinn = (C @ P @ C.T + R)[0, 0]
    x = np.zeros(2); xh = np.zeros(2)          # deviation of true state and filter estimate from the no-event baseline
    x = A_true @ x + B_true[:, 0] * act + np.array([0, jump])
    xh = A_m @ xh + B_m[:, 0] * act            # prior prediction uses logged action
    r = []
    for k in range(K):
        inn = (C @ x - C @ xh)[0]; r.append(inn)
        xh = xh + Kg[:, 0] * inn               # update
        x = A_true @ x; xh = A_m @ xh
    r = np.array(r); return float(np.sqrt((r ** 2).sum() / Sinn))
out = {}
delta = 0.05
for beta in [1.0, 0.86, 0.0]:
    Bm = beta * B
    d_viol = signature(A, B, A, Bm, delta, 0.0)
    d_law = signature(A, B, A, Bm, 0.0, delta / h)      # action a=delta/h changes velocity by delta (and position by h*delta)
    out[f'beta{beta}'] = dict(dprime_violation=d_viol, dprime_lawful_control=d_law, specificity=1 - d_law / d_viol)
# model with wrong friction: lawful control and violation
for mu_hat in [0.5, 1.0, 2.0]:
    Am = A_of(mu_hat)
    out[f'muhat{mu_hat}'] = dict(dprime_violation=signature(A, B, Am, B, delta, 0.0), dprime_lawful_control=signature(A, B, Am, B, 0.0, delta / h))
json.dump(out, open('experiments/out/track3_spring_voe.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
