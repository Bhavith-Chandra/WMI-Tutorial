import sys; sys.path.insert(0,'paper/tools')
import numpy as np
from lgcore import A_of, Q_of, C, h, kalman
from scipy.linalg import solve_discrete_lyapunov as dlyap
np.set_printoptions(precision=4, suppress=True)
B=np.array([[h*h],[h]])
def markov(A,B,C,K): return np.array([(C@np.linalg.matrix_power(A,k)@B)[0,0] for k in range(K)])
def hankel(g,r): return np.array([[g[i+j] for j in range(r)] for i in range(r)])
def ho_kalman(g,n,r):
    H=hankel(g,r+1); Hm=H[:r,:r]; Hp=H[1:r+1,:r]
    U,s,Vt=np.linalg.svd(Hm); U=U[:,:n]; S=np.diag(np.sqrt(s[:n])); V=Vt[:n]
    O=U@S; Qc=S@V
    Ahat=np.linalg.pinv(O)@Hp@np.linalg.pinv(Qc)
    return Ahat, np.linalg.svd(Hm,compute_uv=False)
A=A_of(1.0)
g=markov(A,B,C,40)
print('true poles', np.linalg.eigvals(A), 'mod', abs(np.linalg.eigvals(A)))
# (1) planted wide model: z = P m (rank 2) plus 3 junk dims: one uncontrollable mode (lambda .99), one unobservable (lambda .5), one neither
rng=np.random.default_rng(0)
n=5; T=rng.normal(size=(n,n))
Abig=np.zeros((n,n)); Abig[:2,:2]=A; Abig[2,2]=0.99; Abig[3,3]=0.5; Abig[4,4]=0.9
Abig[3,0]=0.3  # unobservable mode driven by state (controllable, not observable)
Bbig=np.vstack([B,[[0],[1.0],[0]]]); Cbig=np.hstack([C,[[0.7,0,0]]])  # mode2 observable, not controllable
Ab=T@Abig@np.linalg.inv(T); Bb=T@Bbig; Cb=Cbig@np.linalg.inv(T)
gb=markov(Ab,Bb,Cb,40)
print('planted wide model Markov max diff', np.max(abs(gb-g)))
Ah,s=ho_kalman(gb,2,15); print('HSV-like Hankel SVs of wide model', s[:5])
print('Ho-Kalman poles from wide model', np.linalg.eigvals(Ah))
# Hankel SVs from full state-space Gramians (balanced): true system
Wc=dlyap(A,B@B.T); Wo=dlyap(A.T,C.T@C); print('true HSV', np.sqrt(np.linalg.eigvals(Wc@Wo).real))
Wcb=dlyap(Ab,Bb@Bb.T); Wob=dlyap(Ab.T,Cb.T@Cb); print('wide-model HSV', np.sort(np.sqrt(abs(np.linalg.eigvals(Wcb@Wob).real)))[::-1])
print('wide-model controllability Gramian eig', np.sort(np.linalg.eigvalsh((Wcb+Wcb.T)/2))[::-1])
# (2) negative control: model with wrong friction mu=2 -> implied poles -> recover mu
for mu_m in [0.5,1.0,2.0]:
    gm=markov(A_of(mu_m),B,C,40); Ah,_=ho_kalman(gm,2,15); lam=np.linalg.eigvals(Ah)
    # recover (mu,kappa): trace = 2 - kap h^2 - mu h ; det = 1 - mu h  (det of A_of: check)
    tr=np.trace(Ah).real; de=np.linalg.det(Ah).real
    mu_hat=(1-de)/h; kap_hat=(2-tr-mu_hat*h)/h**2
    print(f'model mu={mu_m}: Markov L2 diff {np.linalg.norm(gm-g):.4f}, implied mu {mu_hat:.4f}, kappa {kap_hat:.4f}')
print('det A_of(mu)=', np.linalg.det(A_of(1.3)), '1-mu h=',1-1.3*h)
# (3) frequency response
def frf(A,B,C,w): z=np.exp(1j*w); return (C@np.linalg.solve(z*np.eye(len(A))-A,B))[0,0]
for w in [0.01,0.1,0.3,1.0,3.0]:
    print(f'w={w}: |H| true {abs(frf(A,B,C,w)):.4f}  mu=2 {abs(frf(A_of(2.0),B,C,w)):.4f}  phase true {np.angle(frf(A,B,C,w)):.3f}')
# (4) implied noise ratio from filter gain: K as function of q=sw^2/R
R0=np.array([[0.02**2]])
print('Kalman gain vs log10(sw^2/sv^2):')
for sw in [0.02,0.05,0.1,0.2,0.5]:
    P,S,K=kalman(A,Q_of(sw),R0); print(f' sw={sw} ratio={np.log10(sw**2/0.02**2):.2f} K={K.ravel()}')
# scale invariance check: multiply Q and R by same factor
P,S,K1=kalman(A,Q_of(0.1),R0); P,S,K2=kalman(A,Q_of(0.1)*9,R0*9); print('K invariant to common scale:', np.allclose(K1,K2))
# (5) innovation autocorrelation of mis-specified filter (exact): filter with model (Am,Km) on true world (A,Q,R)
def innov_acf(Am,Km,A,Q,R,L=8):
    # joint state [s; m_pred] where m_pred is model's predicted state; innovation e=o - C m_pred = C s + v - C m_pred
    # m_pred_{t+1} = Am( m_pred + Km (C s + v - C m_pred)); s_{t+1}=A s + w
    n=2; F=np.block([[A,np.zeros((n,n))],[Am@Km@C, Am@(np.eye(n)-Km@C)]])
    G=np.block([[np.eye(n),np.zeros((n,1))],[np.zeros((n,n)),Am@Km]])
    W=np.block([[Q,np.zeros((n,1))],[np.zeros((1,n)),R]])
    Sig=dlyap(F,G@W@G.T)
    Hm=np.hstack([C,-C])  # e = Hm x + v
    c0=(Hm@Sig@Hm.T+R)[0,0]
    acf=[]
    for k in range(1,L+1):
        # cov(e_{t+k}, e_t) = Hm F^k Sig Hm^T + Hm F^{k-1} G [0;R] (v_t enters via Am Km)
        ck=Hm@np.linalg.matrix_power(F,k)@Sig@Hm.T + Hm@np.linalg.matrix_power(F,k-1)@G@np.vstack([np.zeros((n,1)),R])
        acf.append(ck[0,0]/c0)
    return np.array(acf)
Q=Q_of(0.1); R=R0
P,S,K=kalman(A,Q,R)
print('ACF optimal filter (should be ~0):', innov_acf(A,K,A,Q,R))
Am=A_of(2.0); P2,S2,K2=kalman(Am,Q,R); print('ACF filter w/ mu=2:', innov_acf(Am,K2,A,Q,R))
P3,S3,K3=kalman(A,Q_of(0.02),R); print('ACF filter w/ under-trusted obs (sw=.02):', innov_acf(A,K3,A,Q,R))
