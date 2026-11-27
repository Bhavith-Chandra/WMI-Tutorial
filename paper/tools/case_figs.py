import sys, pickle, glob; sys.path.insert(0,'experiments/code')
import numpy as np
from style import *
from matplotlib.patches import Rectangle
OUT='experiments/out'; FIG='../figures/cases'
def load(prefix):
    seeds=sorted(int(f.split('seed')[-1].split('.')[0]) for f in glob.glob(f'{OUT}/{prefix}_seed*.pkl'))
    return [pickle.load(open(f'{OUT}/{prefix}_seed{s}.pkl','rb')) for s in seeds]
RA=load('caseA'); RB=load('caseB')
# ---- rollouts after joint edits (seed 0) ----
tr=RA[0]['A1']['pos_x+0.1']['_traj']
err=np.linalg.norm(tr['pred']-tr['true'],axis=-1).mean(1); nocol=~tr['cols'].any(1)
cand=np.where(nocol)[0]; order=cand[np.argsort(err[cand])]
eps=[order[int(0.5*(len(order)-1))]]
fig,axes=plt.subplots(1,2,figsize=(6.0,3.2))
for row,(name,lab) in enumerate([('pos_x+0.1',r'(a) position edit'),('vel_u+0.3',r'(b) velocity edit')]):
    t=RA[0]['A1'][name]['_traj']
    for c,e in enumerate(eps):
        ax=axes[row]; s0=t['s0'][e,:2]
        oh,mh=t['obs_hist'][e],t['mask_hist'][e]; vis=mh<.5
        P=[np.r_[[s0],t['true'][e]],np.r_[[s0],t['pred'][e]],t['true_edit'][e],t['pred_edit'][e]]
        allp=np.concatenate(P+[oh[vis][-6:]]); lo=allp.min(0); hi=allp.max(0); cen=(lo+hi)/2; half=max((hi-lo).max()/2+0.03,0.12)
        ax.axvspan(0.45,0.55,color='0.90',lw=0,zorder=0)
        if cen[0]-half<0.5<cen[0]+half: ax.text(0.5,cen[1]+half*0.92,'occluder',ha='center',va='top',fontsize=7,color='0.4')
        for wv in (0,1): ax.axvline(wv,color='0.3',lw=0.8); ax.axhline(wv,color='0.3',lw=0.8)
        ax.plot(oh[vis,0],oh[vis,1],'.',color='0.65',ms=3,label='observed history')
        for arr,col,ls,l in [(P[0],'k','-','true future'),(P[1],ENC,'--','model, no edit'),(P[2],TRUE,'-','simulator after edit'),(P[3],IMG,'--','model after edit')]:
            ax.plot(arr[:,0],arr[:,1],color=col,ls=ls,lw=1.4,label=l)
        ax.plot(*s0,'o',color='k',ms=3.5)
        ax.set_xlim(cen[0]-half,cen[0]+half); ax.set_ylim(cen[1]-half,cen[1]+half); ax.set_aspect('equal')
        sg='-' if (row==0 and t['s0'][e,0]+0.1>1.0) else '+'
        ax.set_title(lab+(f' $p_x{sg}0.1$' if row==0 else ' $q_x+0.3$'),fontsize=8.5)
        ax.tick_params(labelsize=7.5); ax.set_xlabel('$p_x$'); ax.set_ylabel('$p_y$')
h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,ncol=3,loc='upper center',bbox_to_anchor=(0.5,1.0),fontsize=7.5)
fig.tight_layout(rect=(0,0.02,1,0.86)); fig.savefig(f'{FIG}/fig_caseA_rollouts.pdf'); plt.close(fig)
# ---- edit effects ----
fig,axes=plt.subplots(1,2,figsize=(5.6,2.2),sharey=True); k=np.arange(1,17)
for ax,name,lab in [(axes[0],'pos_x+0.1','(a) position edit $p_x\\pm0.1$'),(axes[1],'vel_u+0.3','(b) velocity edit $q_x+0.3$')]:
    for q,col,ls,l in [('effect_true_by_k',TRUE,'-','true effect'),('effect_model_by_k',IMG,'--','model effect'),('effect_err_by_k',GREY,':','error of the effect')]:
        a=np.array([r['A1'][name][q] for r in RA]); m=a.mean(0); s=a.std(0)
        ax.plot(k,m,color=col,ls=ls,label=l); ax.fill_between(k,m-s,m+s,color=col,alpha=0.18,lw=0)
    ax.set_xlabel('imagined step $k$'); ax.set_title(lab,fontsize=8)
axes[0].set_ylabel('mean change in position'); axes[1].legend(loc='center right')
plt.close(fig)  # edit-effects figure not used in v4
# ---- planner ----
fig,axes=plt.subplots(1,2,figsize=(5.4,2.2)); xs=np.arange(2); wdt=0.35; SG=['sigma=1.0','sigma=3.0']
for j,(q,lab,col) in enumerate([('real_return_chosen','chosen plan',ENC),('real_return_random','random plan','0.7')]):
    a=np.array([[r['A4'][sg][q] for sg in SG] for r in RA])
    axes[0].bar(xs+(j-0.5)*wdt,-a.mean(0),wdt,yerr=a.std(0),color=col,label=lab,error_kw=dict(lw=0.6,capsize=1.5))
a=np.array([[r['A4'][sg]['real_return_oracle_best_candidate'] for sg in SG] for r in RA])
axes[0].plot(xs,-a.mean(0),'_',color='k',ms=16,mew=1.5,label='best candidate')
axes[0].set_xticks(xs); axes[0].set_xticklabels(['training force','3$\\times$ training force']); axes[0].set_ylabel('real final distance to goal'); axes[0].legend(fontsize=6.5)
axes[0].set_title('(a) does the plan work?',fontsize=8)
for j,(q,lab,col) in enumerate([('pred_minus_real_chosen','chosen plan',ENC),('pred_minus_real_random','random plan','0.7')]):
    a=np.array([[r['A4'][sg][q] for sg in SG] for r in RA]); m=a.mean(0)
    axes[1].bar(xs+(j-0.5)*wdt,m,wdt,yerr=a.std(0),color=col,label=lab,error_kw=dict(lw=0.6,capsize=1.5))
    for x_,v,sd_ in zip(xs+(j-0.5)*wdt,m,a.std(0)): axes[1].text(x_,v+sd_+0.004,f'{v:.3f}',ha='center',fontsize=6.5)
axes[1].set_xticks(xs); axes[1].set_xticklabels(['training force','3$\\times$ training force']); axes[1].set_ylabel('predicted $-$ real return'); axes[1].legend(fontsize=6.5,loc='upper left')
axes[1].set_title('(b) how optimistic is it?',fontsize=8); axes[1].set_ylim(0,0.135)
plt.close(fig)  # planner figure not used in v4
# ---- Case B probes + heads ----
import tfm
VARS=['x','y','u','w','mu']; NAMES={'x':'$p_x$','y':'$p_y$','u':'$q_x$','w':'$q_y$','mu':'$\\mu$'}
COL={'x':'k','y':GREY,'u':ENC,'w':TRUE,'mu':ORANGE}
fig=plt.figure(figsize=(6.6,2.8)); gs=fig.add_gridspec(2,3,height_ratios=[1,1],width_ratios=[1,1,1.25])
L=np.arange(tfm.NL+1)
for c,(reg,lab) in enumerate([('visible_pair','(a) visible steps'),('occluded','(b) occluded steps')]):
    ax=fig.add_subplot(gs[:,c])
    ends={}
    for var in VARS:
        j=VARS.index(var)
        m=np.array([[r['B1_layer_probes'][f'trained/layer{l}/{reg}'][j] for l in L] for r in RB]).mean(0)
        u=np.array([[r['B1_layer_probes'][f'untrained/layer{l}/{reg}'][j] for l in L] for r in RB]).mean(0)
        ax.plot(L,m,color=COL[var],marker='o',ms=3); ax.plot(L,u,color=COL[var],ls=':',lw=0.8)
        ends[var]=m[-1]
    ys=sorted(ends.items(),key=lambda kv:kv[1]); prev=-1
    for var,yv in ys:
        yv=max(yv,prev+0.095); prev=yv; ax.text(L[-1]+0.12,yv,NAMES[var],color=COL[var],fontsize=7.5,va='center')
    ax.set_xticks(L); ax.set_xticklabels(['embed.','layer 1','layer 2']); ax.set_ylim(-0.05,1.05); ax.set_xlim(-0.15,2.6)
    ax.set_title(lab,fontsize=8)
    if c==0: ax.set_ylabel('probe $R^2$ (dotted: untrained)')
hd=[f'L{l}H{h}' for l in range(tfm.NL) for h in range(tfm.NH)]
att=np.array([[r['B2_attention']['trained'][k]['occluded_query_att_to_last_visible'] for k in hd] for r in RB])
abl=np.array([[r['B3_heads']['ablation'][k]['mean_d_err_occluded'] for k in hd] for r in RB])
o=np.argsort(-att,1); att_r=np.take_along_axis(att,o,1); abl_r=np.take_along_axis(abl,o,1); x=np.arange(len(hd))+1
ax1=fig.add_subplot(gs[0,2]); ax1.bar(x,att_r.mean(0),0.6,yerr=att_r.std(0),color=HEAD,error_kw=dict(lw=0.5,capsize=1))
ub=np.mean([r['B2_attention']['trained']['uniform_baseline_occluded_queries'] for r in RB]); ax1.axhline(ub,color=GREY,ls=':',lw=0.8)
ax1.set_ylabel('attention to\nlast visible',fontsize=7.5); ax1.tick_params(labelsize=7); ax1.set_xticks(x); ax1.set_xticklabels([]); ax1.set_title('(c) all eight heads, ranked',fontsize=8)
ax2=fig.add_subplot(gs[1,2]); ax2.bar(x,abl_r.mean(0),0.6,yerr=abl_r.std(0),color=IMG,error_kw=dict(lw=0.5,capsize=1))
ax2.set_ylabel('error increase\nwhen ablated',fontsize=7.5); ax2.tick_params(labelsize=7); ax2.set_xticks(x); ax2.set_xlabel('head rank')
fig.tight_layout(w_pad=0.6,h_pad=0.3); fig.savefig(f'{FIG}/fig_caseB_probes_heads.pdf'); plt.close(fig)
print('ok')
