import sys, numpy as np, torch
sys.path.insert(0,'experiments/code')
import common as C
torch.set_num_threads(2); torch.manual_seed(0)
OUT='experiments/out'; SCALE=5.0; DT=C.DT
z=np.load(f'{OUT}/data.npz'); D={k:z[k] for k in z.files}
def split(s): return {k[len(s)+1:]:D[k] for k in D if k.startswith(s+'_')}
te=split('test'); ho=split('heldout')
def load(seed,kind='trained'):
    m=C.WorldModel(S=SCALE); m.load_state_dict(torch.load(f'{OUT}/model_{kind}_s{seed}.pt')); m.eval(); return m
K=12; T0=20
def select(ep, n=300):
    # starts at T0, visible, ball in [0.3,0.7]^2 ... use any; we will gate by true-trajectory wall contact under zero actions
    s=ep['states'][:,T0]; ok=[]
    for i in range(len(s)):
        st,col=C.rollout_np(s[i:i+1], np.zeros((1,K,2)))
        if not col.any() and ep['mask'][i,:T0+1].sum()==0: ok.append(i)
    return np.array(ok[:n])
def markov_model(m, ep, idx, gain=1.0):
    obs=C.to_t(ep['obs'][idx,:T0+1]); mask=C.to_t(ep['mask'][idx,:T0+1]); acts=C.to_t(ep['actions'][idx,:T0+1])
    with torch.no_grad(): h=m.filter(obs,mask,acts)[:,-1]   # filtered state at T0 (has seen o_T0, a_{T0-1})
    a=torch.zeros(len(idx),K,2,requires_grad=True)
    pos=m.dec(m.imagine(h, gain*a).reshape(-1,m.H)).reshape(len(idx),K,2)
    G=np.zeros((len(idx),K,2,2))  # G[i,k,out,in] = d pos_{T0+1+k} / d a_{T0}
    for k in range(K):
        for o in range(2):
            gr,=torch.autograd.grad(pos[:,k,o].sum(), a, retain_graph=True)
            G[:,k,o,:]=gr[:,0,:].numpy()
    return G, pos.detach().numpy()
def markov_true(mu):
    d=1-mu*DT; k=np.arange(1,K+1); return DT*DT*(1-d[:,None]**k[None])/(1-d[:,None])
def fit_pole(g):  # g: (N,K) diag markov for one axis; differences dg_k = dt^2 d^k -> log-linear fit over k=0..5
    dg=np.diff(np.concatenate([np.zeros((len(g),1)),g],1),axis=1)[:,:6]
    dg=np.clip(dg,1e-9,None); k=np.arange(6)
    slope=np.polyfit(k,np.log(dg).T,1)[0]; return np.exp(slope), dg[:,0]
def free_pole(m, ep, idx):
    _,pos=markov_model(m,ep,idx)
    v=np.diff(pos,axis=1)  # imagined velocity*dt from step 1..K
    sp=np.linalg.norm(v,axis=2); r=(sp[:,1:7]/np.clip(sp[:,:6],1e-6,None)); return np.median(r,1), sp[:,0]
res={}
for seed in [0,1,2]:
  for name,ep in [('test',te),('heldout',ho)]:
    idx=select(ep)
    mu=ep['states'][idx,T0,4]
    for kind in ['trained','untrained']:
        m=load(seed,kind)
        G,_=markov_model(m,ep,idx)
        diag=0.5*(G[:,:,0,0]+G[:,:,1,1]); off=0.5*(abs(G[:,:,0,1])+abs(G[:,:,1,0]))
        gt=markov_true(mu)
        dpole,g1=fit_pole(diag); mu_forced=(1-dpole)/DT
        fpole,v0=free_pole(m,ep,idx); mu_free=(1-fpole)/DT
        rel=np.median(np.linalg.norm(diag-gt,axis=1)/np.linalg.norm(gt,axis=1))
        print(f's{seed} {name:7s} {kind:9s} n={len(idx)} relMarkovErr={rel:.3f} g1/dt^2={np.median(g1)/DT**2:.3f} '
              f'gK model/true={np.median(diag[:,-1]/gt[:,-1]):.3f} off/diag@K={np.median(off[:,-1]/abs(diag[:,-1])):.3f} '
              f'mu_true med={np.median(mu):.2f} mu_forced med={np.median(mu_forced):.2f} corr={np.corrcoef(mu,mu_forced)[0,1]:.2f} '
              f'mu_free med={np.median(mu_free):.2f} corr={np.corrcoef(mu,mu_free)[0,1]:.2f}', flush=True)
        if kind=='trained' and name=='test':
            G8,_=markov_model(m,ep,idx,gain=0.8); print('   planted gain 0.8: ratio', np.median((G8[:,:,0,0]/G[:,:,0,0])))
            # Hankel SVs of averaged diag markov (per axis x) built from model vs truth (mean over episodes)
            def hsv(g,r=6):
                H=np.array([[g[i+j] for j in range(r)] for i in range(r)]); s=np.linalg.svd(H,compute_uv=False); return s/s[0]
            # MIMO Hankel with 2x2 blocks per episode, average normalized SVs
            def mimo_hsv(Gi,r=5):
                H=np.block([[Gi[i+j] for j in range(r)] for i in range(r)]); s=np.linalg.svd(H,compute_uv=False); return s/s[0]
            sv=np.median(np.array([mimo_hsv(G[i]) for i in range(len(idx))]),0)
            Gt=np.zeros((len(idx),K,2,2)); Gt[:,:,0,0]=gt; Gt[:,:,1,1]=gt
            svt=np.median(np.array([mimo_hsv(Gt[i]) for i in range(len(idx))]),0)
            print('   MIMO Hankel normalized SVs model', np.round(sv[:7],4)); print('   MIMO Hankel normalized SVs true ', np.round(svt[:7],4))
