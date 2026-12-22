from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'/'phase2'; F=ROOT/'figures'; T=ROOT/'tables'
F.mkdir(exist_ok=True); T.mkdir(exist_ok=True)

mpl.rcParams.update({
    'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,
    'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':6.8,
    'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
    'lines.linewidth':1.35,'lines.markersize':4.5,
})
C0='#176B91'; C1='#CB6727'; C2='#208A79'; C3='#8060A5'; GRAY='#6B7280'

def save(fig,name):
    fig.savefig(F/f'{name}.pdf',bbox_inches='tight',pad_inches=.035)
    fig.savefig(F/f'{name}.png',dpi=240,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)

cf=pd.read_csv(D/'counterfactual_metrics.csv')
# Main figure: visible contrast + scale control + matched-state response.
hi=cf[cf['split']=='high_visibility'].copy(); inc=cf[cf['split']=='dtgt_gt_1e-8'].copy()
order=['vicreg_nocrop_s42','vicreg_nocrop_s43']; labels=['Seed 42','Seed 43']; colors=[C0,C1]
fig,axs=plt.subplots(1,3,figsize=(5.5,1.85),layout='constrained')
xs=np.arange(2)
for i,(ck,label,col) in enumerate(zip(order,labels,colors)):
    r=hi[hi.checkpoint==ck].iloc[0]
    # raw response magnitudes
    axs[0].scatter(i-.09,r.median_D_tgt,s=30,marker='o',color=col,label='Target' if i==0 else None)
    axs[0].scatter(i+.09,r.median_D_pred,s=30,marker='s',color=col,label='Predictor' if i==0 else None)
    axs[0].plot([i-.09,i+.09],[r.median_D_tgt,r.median_D_pred],color=col,alpha=.45,lw=.9)
    # variance normalized response
    axs[1].scatter(i-.09,r.median_D_tgt_norm,s=30,marker='o',color=col,label='Target' if i==0 else None)
    axs[1].scatter(i+.09,r.median_D_pred_norm,s=30,marker='s',color=col,label='Predictor' if i==0 else None)
    axs[1].plot([i-.09,i+.09],[r.median_D_tgt_norm,r.median_D_pred_norm],color=col,alpha=.45,lw=.9)
for ax,title,ylab in [(axs[0],'(a) Visible counterfactuals','Median latent response'),(axs[1],'(b) Variance normalized','Median normalized response')]:
    ax.set_yscale('log'); ax.set_xticks(xs,labels); ax.set_title(title); ax.set_ylabel(ylab); ax.grid(axis='y',alpha=.17)
axs[0].legend(frameon=False,loc='lower left')
# state/action sensitivity ratios: included and high visibility
w=.27
for i,(ck,label,col) in enumerate(zip(order,labels,colors)):
    a=inc[inc.checkpoint==ck].iloc[0]; h=hi[hi.checkpoint==ck].iloc[0]
    axs[2].scatter(i-w/2,a.median_D_state_over_D_action,s=32,marker='o',color=col,label=r'$D_{tgt}>10^{-8}$' if i==0 else None)
    axs[2].scatter(i+w/2,h.median_D_state_over_D_action,s=32,marker='^',color=col,label='High visibility' if i==0 else None)
axs[2].set_yscale('log'); axs[2].set_xticks(xs,labels); axs[2].set_title('(c) State vs action control'); axs[2].set_ylabel(r'Median $D_{state}/D_{action}$'); axs[2].grid(axis='y',alpha=.17); axs[2].legend(frameon=False,loc='lower left')
save(fig,'visibility_action_control')

# Four-seed matched action/no-action: paired points, no lines across independent seeds.
fr=pd.read_csv(D/'final_checkpoint_results.csv')
seeds=[42,43,44,45]
fig,axs=plt.subplots(1,3,figsize=(5.5,1.85),layout='constrained')
for s in seeds:
    a=fr[(fr.objective=='vicreg')&(fr.condition_on_action==True)&(fr.seed==s)].iloc[0]
    n=fr[(fr.objective=='vicreg')&(fr.condition_on_action==False)&(fr.seed==s)].iloc[0]
    x=s
    axs[0].plot([x-.09,x+.09],[a['MSE@10'],n['MSE@10']],color=GRAY,alpha=.45,lw=.8)
    axs[0].scatter(x-.09,a['MSE@10'],color=C0,marker='o',s=27,label='Action' if s==42 else None)
    axs[0].scatter(x+.09,n['MSE@10'],color=C1,marker='s',s=27,label='No action' if s==42 else None)
    axs[1].plot([x-.09,x+.09],[a['pred_rank@1'],n['pred_rank@1']],color=GRAY,alpha=.45,lw=.8)
    axs[1].scatter(x-.09,a['pred_rank@1'],color=C0,marker='o',s=27,label='Action' if s==42 else None)
    axs[1].scatter(x+.09,n['pred_rank@1'],color=C1,marker='s',s=27,label='No action' if s==42 else None)
    axs[2].bar(x,float(a['shuffle_change_pct']),width=.56,color=C0 if float(a['shuffle_change_pct'])>=0 else C1)
axs[0].set(title='(a) 10-step latent error',ylabel='MSE@10'); axs[0].legend(frameon=False,loc='upper right')
axs[1].set(title='(b) Horizon-1 predicted rank',ylabel='Effective rank@1')
axs[2].axhline(0,color=GRAY,lw=.7); axs[2].set(title='(c) Action replacement',ylabel='Boundary error change (%)')
for ax in axs:
    ax.set_xticks(seeds); ax.set_xlabel('Training seed'); ax.grid(axis='y',alpha=.17)
save(fig,'four_seed_audit_phase2')

# Objective figure: individual seeds, no pseudo-CI, plus target/pred rank at h=1.
fig,axs=plt.subplots(1,3,figsize=(5.5,1.85),layout='constrained')
ks=[1,5,10]
for obj,col,mark,name in [('vicreg',C0,'o','VICReg'),('mse',C1,'s','MSE-only')]:
    for s,ls in [(42,'-'),(43,'--')]:
        r=fr[(fr.objective==obj)&(fr.condition_on_action==True)&(fr.seed==s)].iloc[0]
        axs[0].plot(ks,[r[f'MSE@{k}'] for k in ks],marker=mark,ls=ls,color=col,label=f'{name} / {s}')
        axs[1].plot(ks,[r[f'VN-MSE@{k}'] for k in ks],marker=mark,ls=ls,color=col)
axs[0].set_yscale('log'); axs[1].set_yscale('log')
axs[0].set(title='(a) Prediction error',ylabel='Latent MSE'); axs[1].set(title='(b) Scale-normalized error',ylabel='Variance-normalized MSE')
for ax in axs[:2]: ax.set_xticks(ks); ax.set_xlabel('Rollout horizon'); ax.grid(axis='y',alpha=.17)
axs[0].legend(frameon=False,fontsize=6.2,loc='lower right')
# rank@1 for prediction and target, each individual seed
cats=[('vicreg','Prediction'),('vicreg','Target'),('mse','Prediction'),('mse','Target')]
x=np.arange(len(cats)); xt=['VICReg\npred','VICReg\ntarget','MSE\npred','MSE\ntarget']
for j,(obj,branch) in enumerate(cats):
    for s,dx,marker in [(42,-.08,'o'),(43,.08,'s')]:
        r=fr[(fr.objective==obj)&(fr.condition_on_action==True)&(fr.seed==s)].iloc[0]
        val=r['pred_rank@1' if branch=='Prediction' else 'target_rank@1']
        axs[2].scatter(j+dx,val,s=30,marker=marker,color=C0 if obj=='vicreg' else C1,label=f'Seed {s}' if j==0 else None)
axs[2].set_xticks(x,xt); axs[2].set(title='(c) Horizon-1 spectral rank',ylabel='Effective rank@1'); axs[2].grid(axis='y',alpha=.17); axs[2].legend(frameon=False,loc='upper right')
save(fig,'corrected_objectives_phase2')

# TeX: final checkpoint summary (original dump)
rows=[]
for _,r in fr.iterrows():
    label=('VICReg' if r.objective=='vicreg' else 'MSE-only')+(' + action' if r.condition_on_action else ', no action')
    rows.append(f"{label} & {int(r.seed)} & {r['MSE@1']:.5f} & {r['MSE@5']:.5f} & {r['MSE@10']:.5f} & {r['VN-MSE@10']:.3f} & {r['pred_rank@1']:.2f} & {r['target_rank@1']:.2f} \\\\")
(T/'per_seed_rows_phase2.tex').write_text('\n'.join(rows)+'\n')
# Rounded probe/action table rows from the same canonical original-dump evaluation.
rows=[]
for _,r in fr.iterrows():
    label=('VICReg' if r.objective=='vicreg' else 'MSE')+(' + a' if r.condition_on_action else ', no a')
    rows.append(f"{label} & {int(r.seed)} & {100*r.geometry_probe:.2f} & {100*r.stiffness_probe:.2f} & {100*r.contact_probe:.2f} & {r.shuffle_change_pct:+.3f} " + r'\\')
(T/'probe_rows.tex').write_text('\n'.join(rows)+'\n')
# Per-horizon rank table
rows=[]
for _,r in fr.iterrows():
    label=('VICReg+a' if r.objective=='vicreg' and r.condition_on_action else 'VICReg-noa' if r.objective=='vicreg' else 'MSE+a')
    vals=[]
    for k in [1,3,5,10]: vals += [r[f'pred_rank@{k}'],r[f'target_rank@{k}']]
    rows.append(label+f" & {int(r.seed)} & "+' & '.join(f'{v:.2f}' for v in vals)+r' \\')
(T/'rank_horizon_rows.tex').write_text('\n'.join(rows)+'\n')
# High visibility control table
rows=[]
for ck,seed in zip(order,[42,43]):
    r=hi[hi.checkpoint==ck].iloc[0]; q=inc[inc.checkpoint==ck].iloc[0]
    rows.append(f"{seed} & {int(r['n'])} & {r.median_D_tgt:.2e} & {r.median_D_pred:.2e} & {r.median_raw_ratio:.4f} & {r.median_norm_ratio:.4f} & {q.median_D_state_over_D_action:.1f} & {r.median_D_state_over_D_action:.1f} \\\\")
(T/'phase2_counterfactual_rows.tex').write_text('\n'.join(rows)+'\n')
# Upstream stiffness summary table: report ranges across tested times and history for fixed readouts.
sp=pd.read_csv(D/'stiffness_positive_controls.csv')
rows=[]
def acc_range(family, task='stiffness', probes=('linear','mlp')):
    q=sp[(sp.family==family)&(sp.task==task)&(sp.probe.isin(probes))]
    return (100*q.val_acc.min(),100*q.val_acc.max())
def geom_range(family, probes=('linear','mlp')):
    q=sp[(sp.family==family)&(sp.task=='geometry')&(sp.probe.isin(probes))]
    return (100*q.val_acc.min(),100*q.val_acc.max())
for fam,label in [('mechanical','Mechanical $x,v,C,F$'),('mechanical_history','Mechanical history'),('float_full','Float $64\\times64$ raster'),('float_history','Float raster history'),('uint8_full','uint8 $64\\times64$ raster'),('uint8_history','uint8 raster history')]:
    sr=acc_range(fam); gr=geom_range(fam)
    rows.append(f"{label} & {sr[0]:.1f}--{sr[1]:.1f} & {gr[0]:.1f}--{gr[1]:.1f} \\\\")
# privileged material: linear and MLP separately
for probe,label in [('linear','Privileged $\\mu,\\lambda$ (linear)'),('mlp','Privileged $\\mu,\\lambda$ (MLP)')]:
    st=sp[(sp.family=='privileged_mulam')&(sp.task=='stiffness')&(sp.probe==probe)].val_acc.iloc[0]*100
    ge=sp[(sp.family=='privileged_mulam')&(sp.task=='geometry')&(sp.probe==probe)].val_acc.iloc[0]*100
    rows.append(f"{label} & {st:.1f} & {ge:.1f} \\\\")
(T/'stiffness_positive_rows.tex').write_text('\n'.join(rows)+'\n')
print('Wrote Phase-2 figures and tables.')
