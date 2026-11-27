# Exact (closed-form) curves for the linear-Gaussian spring-ball world model.
import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import numpy as np
from lgcore import *
mu,sw,sv=1.0,0.1,0.02
A=A_of(mu);Q=Q_of(sw);R=np.array([[sv**2]])
Ss=stat(A,Q);P,S,K=kalman(A,Q,R)
mp=np.linalg.matrix_power
# LG2: position edit with velocity leak l, perfect (commuting) model
with open(os.path.join(HERE,'..','figures','lg/edit_leak.dat'),'w') as f:
    f.write('k world lm50 lm25 lp25 lp50\n')
    for k in range(0,41):
        Ak=mp(A,k); row=[k]+[(Ak@np.array([1.0,l]))[0] for l in [0,-0.5,-0.25,0.25,0.5]]
        f.write(' '.join(f'{x:.5f}' for x in row)+'\n')
# LG3: rollout error under friction misspecification, deterministic start s0=(0,1)
s0=np.array([0.0,1.0]); L=np.linalg.norm(A,2); print('L',L)
mus=[0.5,0.8,1.25,2.0]
with open(os.path.join(HERE,'..','figures','lg/rollout_err.dat'),'w') as f:
    f.write('k '+' '.join(f'e{i}' for i in range(4))+' traj unif\n')
    Ah=A_of(2.0); deltas=[np.linalg.norm((Ah-A)@mp(Ah,j)@s0) for j in range(60)]
    dbar=max(deltas); print('dbar',dbar, 'delta0',deltas[0])
    for k in range(0,61):
        es=[np.linalg.norm((mp(A_of(m),k)-mp(A,k))@s0) for m in mus]
        traj=sum(L**(k-1-j)*deltas[j] for j in range(k))
        unif=dbar*(1-L**k)/(1-L)
        f.write(' '.join(f'{x:.5f}' for x in [k]+es+[traj,unif])+'\n')
    print('e at 60 for mu2', es[3], 'traj',traj,'unif',unif, 'unif limit', dbar/(1-L))
# LG4: transfer vs refit for imagined states in rotated coordinates (whitened rotation)
Lw=np.linalg.cholesky(Ss); Li=np.linalg.inv(Lw)
def rot(t): c,s=np.cos(t),np.sin(t); return np.array([[c,-s],[s,c]])
with open(os.path.join(HERE,'..','figures','lg/transfer.dat'),'w') as f:
    f.write('k enc refit t15 t30 t45\n')
    for k in range(0,31):
        Spred=mp(A,k)@S@mp(A,k).T+sum(mp(A,j)@Q@mp(A,j).T for j in range(k))
        Sm=Ss-Spred
        vals=[r2_from(Ss,S)[1], r2_from(Ss,Spred)[1]]
        for deg in [15,30,45]:
            M=Lw@rot(np.deg2rad(deg))@Li
            Err=Spred+(np.eye(2)-M)@Sm@(np.eye(2)-M).T
            vals.append(r2_from(Ss,Err)[1])
        f.write(' '.join(f'{x:.5f}' for x in [k]+vals)+'\n')
        if k in (0,1,5,10,30): print(k,np.round(vals,3))
