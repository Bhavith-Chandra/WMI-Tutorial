# Calibration of the encoded-state velocity probe on encoded (visible / occluded) and imagined (k=1) states.
import os, sys, json; sys.path.insert(0,os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','experiments','code')))
import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import numpy as np, torch
import common as C
from analysis import Ridge, flat, load_models, filt, T0
from train import load_data
torch.set_num_threads(1)
data=load_data(); tr,te=data['train'],data['test']; out={}
for seed in [0,1,2]:
    M=load_models(seed)['trained']
    Htr=filt(M,{k:v[:1500] for k,v in tr.items()}); Hte=filt(M,te)
    p=Ridge().fit(flat(Htr),flat(tr['states'][:1500]))
    U=lambda H: H@p.W[:,2]+p.b[2]
    m=te['mask']; vis=(m[:,8:]==0)&(m[:,7:-1]==0); occ=m[:,8:]==1
    H8=Hte[:,8:]; S8=te['states'][:,8:,2]
    with torch.no_grad(): him=M.imagine(C.to_t(Hte[:,T0]),C.to_t(te['actions'][:,T0:T0+1])).numpy()[:,0]
    groups={'vis':(U(H8[vis]),S8[vis]),'occ':(U(H8[occ]),S8[occ]),'im1':(U(him),te['states'][:,T0+1,2])}
    res={}
    for g,(r,t) in groups.items():
        sl,ic=np.polyfit(t,r,1); res[g]=dict(slope=sl,intercept=ic,r2=float(C.r2(t,r)[0]),n=len(t))
        rng=np.random.default_rng(seed); idx=rng.choice(len(t),min(400,len(t)),replace=False)
        np.savetxt(os.path.join(HERE,'..','figures','exp1',f'calib_s{seed}_{g}.dat'),np.c_[t[idx],r[idx]],header='t r',comments='',fmt='%.4f')
    out[seed]=res; print(seed,{g:{k:round(v,3) for k,v in d.items()} for g,d in res.items()})
json.dump(out,open(os.path.join(HERE,'calib.json'),'w'),indent=1)
