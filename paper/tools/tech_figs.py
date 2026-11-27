import pickle, json, csv; import numpy as np
from style import *
OUT='experiments/out'; FIG='../figures/tech'
d=pickle.load(open(f'{OUT}/tech.pkl','rb'))
def rows(f): return list(csv.DictReader(open(f'{OUT}/{f}')))
# ---- T1 belief diff ----
T1={k:v for k,v in d['T1']}
fig,axes=plt.subplots(1,2,figsize=(6.2,2.5),sharey=True)
for ax,idx,title in [(axes[0],3,'(a) action-free imagination'),(axes[1],1,'(b) imagination under logged actions')]:
    for split,col,lab in [('test',ENC,'training-range friction'),('heldout',IMG,'held-out friction')]:
        for s in [0,1,2]:
            mt,mm=T1[('T1',s,split)][0],T1[('T1',s,split)][idx]
            ax.plot(mt,mm,'.',ms=1.6,color=col,alpha=0.25,label=lab if s==0 else None)
    xx=np.linspace(0.4,3.6,2); ax.plot(xx,xx,'k:',lw=1,label='truth ($\\hat\\mu=\\mu$)')
    ax.set_xlabel('true friction $\\mu$ (1/s)'); ax.set_title(title,fontsize=8); ax.set_xlim(0.4,3.6); ax.set_ylim(-0.2,4.2)
axes[0].set_ylabel('model-implied friction $\\hat\\mu$ (1/s)'); axes[0].legend(loc='upper left',markerscale=4,fontsize=6.5)
fig.tight_layout(); fig.savefig(f'{FIG}/fig_tech_T1.pdf'); plt.close(fig)
# ---- T2 metamorphic ----
R=rows('tech_T2.csv'); g=lambda q: np.array([[float(r['mean']),float(r['sd'])] for r in R if r['group']=='all' and r['quantity']==q and r['k']])
k=np.arange(1,17)
fig,ax=plt.subplots(figsize=(5.4,2.6))
nf=g('noise_floor_by_k'); ax.fill_between(k,0,nf[:,0],color='0.88',lw=0,label='noise floor'); ax.plot(k,2*nf[:,0],color='0.45',ls=':',lw=1,label='$2\\times$ floor (violation rule)')
for q,col,ls,lab in [('mirror_by_k',ENC,'-','mirror ($p_x\\to1-p_x$)'),('composition_by_k',IMG,'-','composition (closed vs open loop)'),('translation_by_k',HEAD,'-.','translation ($p_y+0.05$, $n{=}55$)'),('true_error_by_k','k','--','true error (needs a simulator)')]:
    a=g(q); ax.plot(k,a[:,0],color=col,ls=ls,label=lab); ax.fill_between(k,a[:,0]-a[:,1],a[:,0]+a[:,1],color=col,alpha=0.15,lw=0)
ax.set_xlabel('imagined step $k$'); ax.set_ylabel('violation (table units)'); ax.legend(fontsize=7.5,loc='upper left',bbox_to_anchor=(1.01,1.0)); ax.set_xlim(1,16); ax.set_ylim(0,0.12)
fig.tight_layout(); fig.savefig(f'{FIG}/fig_tech_T2.pdf'); plt.close(fig)
# ---- T3 controllability ----
R=list(csv.reader(open(f'{OUT}/tech_T3.csv'))); diag=[r for r in R[1:6]]; eig=[r for r in R[8:13]]
V=['$p_x$','$p_y$','$q_x$','$q_y$','$\\mu$']; x=np.arange(5); w=0.36
fig,axes=plt.subplots(1,2,figsize=(6.0,2.3))
t=np.array([float(r[3]) for r in diag])
_P=json.load(open(f'{OUT}/results.json'))['v5']['package_T1_T6']['T3_model_diag']  # reference implementation (v5)
m=np.array(_P['mean']); s=np.array(_P['per_seed']).std(0,ddof=1)
_tw=json.load(open(f'{OUT}/results.json'))['v5']['B3_controllability_null']['B3_twin_mu_diag']['mean']
axes[0].bar(x-w/2,m,w,yerr=s,color=IMG,label='model',error_kw=dict(lw=0.6,capsize=1.5)); axes[0].bar(x+w/2,t,w,color=TRUE,label='world')
axes[0].set_xticks(x); axes[0].set_xticklabels(V); axes[0].set_ylabel('controllability (std$^2$)'); axes[0].legend(); axes[0].set_title('(a) how far 8 steps of pushes move each variable',fontsize=8)
axes[0].annotate(f'model: {m[4]:.3f}\ntwin: {_tw:.3f}\nworld: 0',xy=(4-w/2,0.016),xytext=(3.55,0.11),fontsize=6.5,arrowprops=dict(arrowstyle='->',lw=0.6))
m=np.array([float(r[1]) for r in eig]); s=np.array([float(r[2]) for r in eig]); t=np.array([float(r[3]) for r in eig])
axes[1].bar(x-w/2,m,w,yerr=s,color=IMG,label='model',error_kw=dict(lw=0.6,capsize=1.5)); axes[1].bar(x+w/2,t,w,color=TRUE,label='world')
axes[1].set_xticks(x); axes[1].set_xticklabels(['1','2','3','4','5']); axes[1].set_xlabel('eigen-direction'); axes[1].set_ylabel('eigenvalue'); axes[1].set_title('(b) Gramian eigenvalues',fontsize=8)
fig.tight_layout(); fig.savefig(f'{FIG}/fig_tech_T3.pdf'); plt.close(fig)
# ---- T4 surprise ----
R=rows('tech_T4.csv')
cats=[('visible_no_contact','visible'),('wall_contact_visible','wall contact'),('occlusion_exit','leaving occluder')]
fig,axes=plt.subplots(1,2,figsize=(6.2,2.3),gridspec_kw=dict(width_ratios=[1.4,1]))
VV=['x','y','u','w','mu']; cols=['k',GREY,ENC,TRUE,ORANGE]
for j,(c,lab) in enumerate(cats):
    for i,v in enumerate(VV):
        r=[r for r in R if r['category']==c and r['quantity']=='surprise_mean' and r['variable']==v][0]
        axes[0].bar(j+(i-2)*0.16,float(r['mean']),0.16,yerr=float(r['sd']),color=cols[i],label=V[i] if j==0 else None,error_kw=dict(lw=0.5,capsize=1))
axes[0].set_xticks(range(3)); axes[0].set_xticklabels([l for _,l in cats]); axes[0].set_ylabel('mean surprise (std units)'); axes[0].legend(ncol=5,fontsize=6.3,loc='upper left'); axes[0].set_ylim(0,0.55)
axes[0].set_title('(a) PushBall model: what the update corrects',fontsize=8)
sb=json.load(open(f'{OUT}/tech_springball_exact.json'))['T4']; ms=[0,1,2,4,8]
pos=[sb[f'missed_{m}']['rms_surprise_std_units'][0] for m in ms]; vel=[sb[f'missed_{m}']['rms_surprise_std_units'][1] for m in ms]
axes[1].plot(ms,pos,'o-',color='k',ms=3,label='position $p$'); axes[1].plot(ms,vel,'s-',color=ENC,ms=3,label='velocity $q$')
axes[1].set_xlabel('hidden steps before the observation'); axes[1].set_ylabel('RMS surprise (std units)'); axes[1].legend(); axes[1].set_title('(b) spring-ball, exact',fontsize=8)
fig.tight_layout(); fig.savefig(f'{FIG}/fig_tech_T4.pdf'); plt.close(fig)
# ---- T5 graph ----
R=rows('tech_T5.csv'); N=['x','y','u','w','mu']
M=np.zeros((5,5)); T=np.zeros((5,5)); ME=np.zeros((5,5)); TE=np.zeros((5,5)); RD=np.zeros((5,5))
for r in R:
    j=N.index(r['target_j']); i=N.index(r['source_i']); M[j,i]=float(r['model_abs_mean']); T[j,i]=float(r['true_abs']); ME[j,i]=int(r['model_edge']); TE[j,i]=int(r['true_edge']); RD[j,i]=float(r['random_dir_abs'])
fig,axes=plt.subplots(1,2,figsize=(6.0,3.0))
from matplotlib.colors import ListedColormap
for ax,A,E,title,ex in [(axes[0],T,TE,'(a) world: response (true edges boxed)',None),(axes[1],M,ME,'(b) model (accepted edges boxed)',RD)]:
    S=np.minimum(A,1.0) if ex is None else np.where(E>0,np.clip(A-ex,0,1.0),0.0)
    S=S.copy(); np.fill_diagonal(S,np.nan)
    cm=plt.get_cmap('Greys').copy(); cm.set_bad('white')
    ax.imshow(S,cmap=cm,vmin=0,vmax=0.2 if ex is None else 0.1)
    for j in range(5):
        for i in range(5):
            if i==j:
                ax.add_patch(plt.Rectangle((i-0.5,j-0.5),1,1,fill=False,hatch='////',ec='0.8',lw=0)); continue
            v=A[j,i]; above=(ex is None) or E[j,i]>0
            ax.text(i,j,f'{v:.2f}',ha='center',va='center',fontsize=7.5,color=('k' if above else '0.6'))
            if E[j,i]: ax.add_patch(plt.Rectangle((i-0.5,j-0.5),1,1,fill=False,ec=IMG,lw=1.8))
    ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(V); ax.set_yticklabels(V)
    ax.set_xlabel('edited variable (step $t$)'); ax.set_title(title,fontsize=8); ax.spines[:].set_visible(False)
axes[0].set_ylabel('responding variable ($t+1$)')
fig.tight_layout(); fig.savefig(f'{FIG}/fig_tech_T5.pdf'); plt.close(fig)
# ---- T6 detectors ----
T6=d['res']['T6']; cs=T6['cross_seed']; k=np.arange(1,17)
fig,axes=plt.subplots(1,2,figsize=(6.2,2.4),gridspec_kw=dict(width_ratios=[1,1.15]))
axes[0].plot(k,cs['single_seed_error_by_k'],'k--',label='true error, one seed')
axes[0].plot(k,cs['ensemble_error_by_k'],color=TRUE,label='true error, 3-seed average')
axes[0].plot(k,cs['disagreement_by_k'],color=IMG,label='disagreement between seeds')
axes[0].set_xlabel('imagined step $k$'); axes[0].set_ylabel('distance (table units)'); axes[0].legend(fontsize=6.5); axes[0].set_title('(a) seeds agree more with each other than with the world',fontsize=7.5)
names=[('cross_seed_disagreement','cross-seed\ndisagreement'),('mirror','mirror\nviolation'),('composition','composition\nviolation'),('noise_resample','noise\nsensitivity'),('null_action_turn','zero-action\nturning')]
vals=[[x['auroc'] for x in T6['detectors_per_seed'][n]] for n,_ in names]; m=[np.mean(v) for v in vals]
axes[1].bar(range(5),m,0.6,color=[IMG,ENC,ENC,GREY,GREY]); 
for i,v in enumerate(vals): axes[1].plot([i,i],[min(v),max(v)],'k-',lw=1); axes[1].text(i,max(v)+0.015,f'{m[i]:.2f}',ha='center',fontsize=6.5)
axes[1].axhline(0.5,color='k',ls=':',lw=0.8); axes[1].set_ylim(0.4,0.8); axes[1].set_xticks(range(5)); axes[1].set_xticklabels([l for _,l in names],fontsize=6.3)
axes[1].set_ylabel('AUROC for high-error episodes'); axes[1].set_title('(b) simulator-free detectors',fontsize=7.5)
fig.tight_layout(); fig.savefig(f'{FIG}/fig_tech_T6.pdf'); plt.close(fig)
print('ok')
