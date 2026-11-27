# Exact R^2 of the best linear readout of velocity from an UNTRAINED random linear RNN driven by the
# observations of the linear-Gaussian spring-ball. Population (infinite-data) readouts from stationary
# covariances, without and with a ridge penalty alpha = rel * tr(Szz)/d (a realistic probe).
import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import numpy as np
from lgcore import *
mu,sw,sv=1.0,0.1,0.02
A=A_of(mu);Q=Q_of(sw);R=np.array([[sv**2]])
Ss=stat(A,Q);P,S,K=kalman(A,Q,R)
kf=r2_from(Ss,S); w2=window_r2(A,Q,R,2); w8=window_r2(A,Q,R,8)
print('KF',kf,'w2',w2,'w8',w8)
rng=np.random.default_rng(0)
def rnn_cov(d,rho):
    Rm,_=np.linalg.qr(rng.standard_normal((d,d))); u=rng.standard_normal((d,1)); n=2+d
    F=np.zeros((n,n)); F[:2,:2]=A; F[2:,:2]=u@C@A; F[2:,2:]=rho*Rm
    G=np.zeros((n,3)); G[:2,:2]=np.eye(2); G[2:,:2]=u@C; G[2:,2:]=u
    W=np.zeros((3,3)); W[:2,:2]=Q; W[2,2]=sv**2
    return dlyap(F,G@W@G.T)
def readout_r2(X,rel):
    Szz=X[2:,2:]; Szs=X[2:,1:2]; vq=X[1,1]
    if rel==0: w=np.linalg.pinv(Szz,rcond=1e-12)@Szs
    else: w=np.linalg.solve(Szz+rel*np.trace(Szz)/len(Szz)*np.eye(len(Szz)),Szs)
    err=vq-2*(w.T@Szs)[0,0]+(w.T@Szz@w)[0,0]
    return 1-err/vq
ds=[1,2,3,4,6,8,12,16,24,32,48,64]; rels=[0,1e-3,1e-2]
out=open(os.path.join(HERE,'..','figures','lg/random_rnn.dat'),'w'); out.write('d r05 r09 r099 r05r3 r05r2 g05 g05r3 g05r2 cond\n')
for d in ds:
    vals={(rho,rel):[] for rho in [0.5,0.9,0.99] for rel in rels}; conds=[]
    for _ in range(50):
        for rho in [0.5,0.9,0.99]:
            X=rnn_cov(d,rho)
            if rho==0.5: conds.append(np.linalg.cond(X[2:,2:]))
            for rel in rels:
                if rho!=0.5 and rel>0: continue
                vals[(rho,rel)].append(readout_r2(X,rel))
    m=lambda k: float(np.median(vals[k]))
    row=[d,m((0.5,0)),m((0.9,0)),m((0.99,0)),m((0.5,1e-3)),m((0.5,1e-2))]
    row+= [max(1-row[1]/kf[1],1e-5),max(1-row[4]/kf[1],1e-5),max(1-row[5]/kf[1],1e-5),float(np.median(conds))]
    out.write(' '.join(f'{x:.8g}' for x in row)+'\n'); print(np.round(row,4), 'range05', np.round([min(vals[(0.5,0)]),max(vals[(0.5,0)])],4))
open(os.path.join(HERE,'..','figures','lg/random_rnn_refs.tex'),'w').write(
 f'\\def\\lgKF{{{kf[1]:.3f}}}\\def\\lgWtwo{{{w2[1]:.3f}}}\\def\\lgWeight{{{w8[1]:.4f}}}\\def\\lgPosKF{{{kf[0]:.3f}}}\\def\\lgKFgapW{{{1-w8[1]/kf[1]:.2e}}}\n')
print('KF eig mod', np.abs(np.linalg.eigvals((np.eye(2)-K@C)@A)))
