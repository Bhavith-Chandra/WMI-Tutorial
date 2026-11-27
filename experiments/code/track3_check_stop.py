import numpy as np, torch, common as C, analysis as A
from train import load_data
DT=C.DT;T0=24;KC=40
te=load_data()['test'];S0=te['states'][:,T0];N=len(S0)
St,_=C.rollout_np(S0,np.zeros((N,KC,2)))
wd=lambda p: np.minimum(np.minimum(p[...,0],1-p[...,0]),np.minimum(p[...,1],1-p[...,1]))
ok=(wd(St[...,:2])>0.05).all(1)&(wd(S0[:,:2])>0.05)
def ratio(P):
    V=np.diff(P,axis=1)/DT; v1=V[:,0]; disp=P[:,-1]-P[:,0]
    sp=np.linalg.norm(v1,axis=-1); return (disp*v1).sum(-1)/(sp**2+1e-9), sp
Pw=np.concatenate([S0[:,None,:2],St[...,:2]],1)[ok]; rw,sw=ratio(Pw)
print('world D median',np.median(rw),'true kappa median',np.median(((1-S0[ok,4]*DT)/S0[ok,4])), 'speed0',np.median(sw))
for s in [0,1,2]:
    m=A.load_models(s)['trained']
    with torch.no_grad():
        H=m.filter(C.to_t(te['obs']),C.to_t(te['mask']),C.to_t(te['actions']))
        Zi=m.imagine(H[:,T0],C.to_t(np.zeros((N,KC,2)))); P=m.dec(Zi).numpy(); p0=m.dec(H[:,T0]).numpy()
    Pm=np.concatenate([p0[:,None],P],1)[ok]; rm,sm=ratio(Pm)
    # decay-based kappa from the model's own speed decay over first 20 steps
    V=np.diff(Pm,axis=1)/DT; c=((V[:,1:21]*V[:,:20]).sum((1,2))/(V[:,:20]**2).sum((1,2)))
    print(s,'model D median',np.median(rm),'speed0 model',np.median(sm),'c->mu',np.median((1-c)/DT),'D implied by own decay',np.median(c/(1-c)*1.0), 'late speed ratio', np.median(np.linalg.norm(V[:,-1],axis=-1)/np.linalg.norm(V[:,0],axis=-1)))
print('per-step speed ratio |v_{k+1}|/|v_k| medians at k=1,3,5,10,20,30 (world const = 1-mu h)')
Vw=np.diff(Pw,axis=1)/DT; sw_=np.linalg.norm(Vw,axis=-1); rw_=sw_[:,1:]/sw_[:,:-1]
print('world',[round(float(np.median(rw_[:,k])),3) for k in [1,3,5,10,20,30]])
for s in [0,1,2]:
    m=A.load_models(s)['trained']
    with torch.no_grad():
        H=m.filter(C.to_t(te['obs']),C.to_t(te['mask']),C.to_t(te['actions']))
        P=m.dec(m.imagine(H[:,T0],C.to_t(np.zeros((N,KC,2))))).numpy(); p0=m.dec(H[:,T0]).numpy()
    Pm=np.concatenate([p0[:,None],P],1)[ok]; V=np.diff(Pm,axis=1)/DT; sp=np.linalg.norm(V,axis=-1); r=sp[:,1:]/sp[:,:-1]
    print('seed',s,[round(float(np.median(r[:,k])),3) for k in [1,3,5,10,20,30]])
from scipy.linalg import eigh
def cons_ratio(V):  # smallest intra/total variance ratio over linear functionals of velocity (u,w) within window
    Fc=V-V.mean(1,keepdims=True); Ci=np.einsum('nki,nkj->ij',Fc,Fc)/Fc.shape[0]/Fc.shape[1]; Ct=np.cov(V.reshape(-1,2).T)
    return float(eigh(Ci,Ct)[0][0])
def speed_cons(V):  # intra/total variance of speed
    s=np.linalg.norm(V,axis=-1); return float(((s-s.mean(1,keepdims=True))**2).mean()/s.var())
print('velocity-charge ratio, window early k=2..12 / late k=22..39; and speed ratio')
print('world', round(cons_ratio(Vw[:,2:13]),4), round(cons_ratio(Vw[:,22:]),4), round(speed_cons(Vw[:,2:13]),4), round(speed_cons(Vw[:,22:]),4))
for s in [0,1,2]:
  for tag in ['trained','untrained']:
    m=A.load_models(s)[tag]
    with torch.no_grad():
        H=m.filter(C.to_t(te['obs']),C.to_t(te['mask']),C.to_t(te['actions']))
        P=m.dec(m.imagine(H[:,T0],C.to_t(np.zeros((N,KC,2))))).numpy(); p0=m.dec(H[:,T0]).numpy()
    Pm=np.concatenate([p0[:,None],P],1)[ok]; V=np.diff(Pm,axis=1)/DT
    print(s,tag, round(cons_ratio(V[:,2:13]),4), round(cons_ratio(V[:,22:]),4), round(speed_cons(V[:,2:13]),4), round(speed_cons(V[:,22:]),4))
