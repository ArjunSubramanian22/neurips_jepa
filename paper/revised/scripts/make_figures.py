"""Regenerate every publication figure/table from packaged numerical artifacts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
R=Path(__file__).resolve().parents[1];D=R/'data';F=R/'figures';T=R/'tables';F.mkdir(exist_ok=True);T.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.5,'lines.markersize':4})
BLUE='#176B91';ORANGE='#CB6727';TEAL='#208A79';PURPLE='#8060A5';GRAY='#6B7280'
def save(fig,name):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.035);fig.savefig(F/(name+'.png'),dpi=240,bbox_inches='tight',pad_inches=.035);plt.close(fig)
raw=D/'reviewer_strengthening';p=pd.read_csv(raw/'01_simulator_counterfactual/physical_divergence_per_example.csv');tg=pd.read_csv(raw/'01_simulator_counterfactual/target_latent_divergence_per_example.csv');pr=pd.read_csv(raw/'01_simulator_counterfactual/predictor_divergence_per_example.csv');bins=pd.read_csv(raw/'02_action_distance/binned_sensitivity.csv');bs=pd.read_csv(raw/'03_episode_bootstrap/bootstrap_summary.csv')
assert len(p)==54600 and len(tg)==109200 and len(pr)==42000
assert not p.duplicated(['episode','t','horizon','intervention']).any()
assert not tg.duplicated(['episode','t','horizon','intervention','checkpoint']).any()
assert not pr.duplicated(['episode','t','intervention','checkpoint']).any()
assert p.episode.nunique()==200 and p.episode.min()==1800 and p.episode.max()==1999
assert (p[p.intervention=='true'].rms_pos==0).all()
runs={x['name']:x for x in json.loads((D/'heldout_evaluation/completed_evaluation.json').read_text())['runs']}
# A diagram of measurable transformations, not generated artwork.
fig,ax=plt.subplots(figsize=(5.5,2.08));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
def box(x,y,w,h,label,color=BLUE):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.014',fc='white',ec=color,lw=1.1));ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=7.4)
def arrow(x1,y1,x2,y2,color=GRAY):ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=9,lw=1,color=color))
box(.015,.39,.145,.22,'Shared\nstate $s_t$',GRAY)
for y,lab,c in [(.73,'Recorded action',BLUE),(.20,'Alternative action',ORANGE)]:
 box(.225,y,.22,.19,'MPM future state\n'+lab,c);box(.51,y,.185,.17,'Quantized\nraster',c);box(.76,y,.22,.17,'Target\nembedding',c)
 arrow(.16,.50,.22,y+.085,c);arrow(.447,y+.085,.505,y+.085,c);arrow(.698,y+.085,.755,y+.085,c)
for x,label in [(.335,'Particle response'),(.6025,'Visible response'),(.87,'Latent response')]:
 ax.plot([x,x],[.41,.71],color=GRAY,lw=.8,ls=':');ax.text(x,.515,label,ha='center',va='center',fontsize=7,bbox={'fc':'white','ec':'none','pad':1})
ax.text(.5,.037,'Separate physical response, observation visibility, and predictor action use.',ha='center',fontsize=7.0,fontweight='bold')
save(fig,'counterfactual_overview')
# Horizon distributions, retaining zeros and differing support counts.
fig,axs=plt.subplots(1,3,figsize=(5.5,1.9),layout='constrained')
for inter,label,color,marker in [('shuffled_same_time','Shuffled',BLUE,'o'),('neutral','Mean action',ORANGE,'s')]:
 for j,col in enumerate(['rms_pos','rms_vel']):
  q=p[p.intervention==inter].groupby('horizon')[col];med=q.median();lo=q.quantile(.25);hi=q.quantile(.75);scale=1e5 if j==0 else 1e3
  axs[j].plot(med.index,med*scale,marker=marker,c=color,label=label);axs[j].fill_between(med.index,lo*scale,hi*scale,color=color,alpha=.12)
 s=p[p.intervention==inter];v=s.groupby('horizon').mse_full.apply(lambda x:(x==0).mean()*100);axs[2].plot(v.index,v,marker=marker,c=color,label=label)
for ax in axs:ax.set_xticks([1,3,5]);ax.set_xlabel('Horizon (observations)');ax.grid(axis='y',alpha=.17);ax.set_ylim(bottom=0)
axs[0].set_title('(a) Particle displacement');axs[0].set_ylabel(r'RMS position $\times 10^{-5}$')
axs[1].set_title('(b) Particle velocity');axs[1].set_ylabel(r'RMS velocity $\times 10^{-3}$')
axs[2].set_title('(c) Identical rasters');axs[2].set_ylabel('Identical raster pairs (%)');axs[2].set_ylim(0,70);axs[2].legend(loc='lower right',frameon=False)
save(fig,'physical_observability')
# Magnitude dependence; linear scale preserves zero target medians.
fig,axs=plt.subplots(1,3,figsize=(5.5,1.9),layout='constrained')
for j,seed in enumerate([42,43]):
 b=bins[bins.checkpoint==f'vicreg_nocrop_s{seed}']
 axs[j].plot(b.quintile,b.tgt_mse_median*1e6,'o-',c=BLUE,label='Target change');axs[j].plot(b.quintile,b.pred_mse_median*1e6,'s--',c=ORANGE,label='Predictor change')
 axs[j].set(title=f'({chr(97+j)}) Seed {seed}',xlabel='Action-distance quintile',ylabel=r'Median latent MSE $\times 10^{-6}$',xticks=[1,2,3,4,5],ylim=(0,100 if seed==42 else 45));axs[j].grid(axis='y',alpha=.17)
axs[0].legend(frameon=False,loc='upper left')
for i,seed in enumerate([42,43]):
 b=bs[(bs.checkpoint==f'vicreg_nocrop_s{seed}')&(bs.metric=='pred_mse')]
 for j,subset in enumerate(['all','command_change']):
  v=b[b.subset==subset].iloc[0];y=i*2+j
  axs[2].errorbar(v.point*1e6,y,xerr=np.array([[v.point-v.ci95_lo],[v.ci95_hi-v.point]])*1e6,fmt='o' if j==0 else 's',color=BLUE if j==0 else ORANGE,capsize=3)
axs[2].set_yticks([0,1,2,3],['42 / all','42 / change','43 / all','43 / change']);axs[2].invert_yaxis();axs[2].set(title='(c) Episode uncertainty',xlabel='Mean predictor change\n'+r'(MSE $\times 10^{-6}$)',xlim=(2.7,4.6));axs[2].grid(axis='x',alpha=.17)
save(fig,'action_sensitivity')
# Four-seed matched architecture study.
fig,axs=plt.subplots(1,3,figsize=(5.5,1.9),layout='constrained');seeds=[42,43,44,45]
for act,col,mark,lbl in [('action',BLUE,'o','Action'),('noaction',ORANGE,'s','No action')]:
 rr=[runs[f'vicreg_{act}_s{s}'] for s in seeds]
 axs[0].plot(seeds,[r['rollout_mse'][9] for r in rr],marker=mark,color=col,label=lbl)
 axs[1].plot(seeds,[r['effective_rank']['pred']['participation_ratio'] for r in rr],marker=mark,color=col,label=lbl)
axs[0].set(title='(a) Held-out rollout',ylabel='10-step latent MSE',ylim=(1.0,1.31));axs[0].legend(frameon=False,loc='upper right')
axs[1].set(title='(b) Predicted spectrum',ylabel='Participation-ratio rank',ylim=(0,16))
vv=[runs[f'vicreg_action_s{s}']['counterfactual']['change']['shuffle_error_change_pct'] for s in seeds]
axs[2].bar(seeds,vv,color=[BLUE if x>=0 else ORANGE for x in vv],width=.6);axs[2].axhline(0,c=GRAY,lw=.7);axs[2].set(title='(c) Action replacement',ylabel='Boundary error change (%)',ylim=(-.019,.052))
for ax in axs:ax.set_xticks(seeds);ax.set_xlabel('Training seed');ax.grid(axis='y',alpha=.17)
save(fig,'four_seed_audit')
# Corrected objective comparison: per-seed curves and task-neutral spectral diagnostic.
fig,axs=plt.subplots(1,3,figsize=(5.5,1.85),layout='constrained')
for obj,col,mark,lbl in [('vicreg',BLUE,'o','VICReg'),('mse',ORANGE,'s','MSE-only')]:
 rr=[runs[f'{obj}_action_s{s}'] for s in [42,43]];ks=[1,5,10]
 for j,field in enumerate(['rollout_mse','vn_mse']):
  ar=np.array([[r[field][k-1] for k in ks] for r in rr]);mean=ar.mean(0);err=np.ptp(ar,0)/2
  axs[j].errorbar(ks,mean,yerr=err,color=col,marker=mark,capsize=2,label=lbl);axs[j].set_yscale('log');axs[j].set_xticks(ks);axs[j].set_xlabel('Rollout horizon');axs[j].grid(axis='y',alpha=.17)
 for s,r in zip([42,43],rr):axs[2].scatter(r['effective_rank']['pred']['participation_ratio'],r['effective_rank']['pred']['eig_frac_top1'],c=col,marker=mark,s=26);axs[2].annotate(str(s),(r['effective_rank']['pred']['participation_ratio'],r['effective_rank']['pred']['eig_frac_top1']),xytext=(3,3),textcoords='offset points',fontsize=6.8)
axs[0].set(title='(a) Prediction error',ylabel='Held-out latent MSE');axs[0].legend(frameon=False,loc='lower right')
axs[1].set(title='(b) Scale-normalized error',ylabel='Variance-normalized MSE')
axs[2].set(title='(c) Spectral concentration',xlabel='Predicted effective rank',ylabel='Top eigenvalue fraction',xlim=(0,15),ylim=(0,.62));axs[2].grid(alpha=.17)
save(fig,'corrected_objectives')
# TeX tables and exact claim source.
head={};summaryrows=[]
for name,r in runs.items():
 s={'name':name,'seed':r['config']['training']['seed'],'objective':r['config']['training']['loss_type'],'action':r['config']['model']['condition_on_action'],'mse1':r['rollout_mse'][0],'mse5':r['rollout_mse'][4],'mse10':r['rollout_mse'][9],'vnmse10':r['vn_mse'][9],'pred_rank':r['effective_rank']['pred']['participation_ratio'],'top1':r['effective_rank']['pred']['eig_frac_top1'],'target_rank':r['effective_rank']['target']['participation_ratio'],'shuffle_change_pct':r['counterfactual']['change']['shuffle_error_change_pct']}
 s.update({k:float(np.mean(v['val_acc'])) for k,v in r['probes'].items()});summaryrows.append(s)
su=pd.DataFrame(summaryrows);su.to_csv(D/'final_run_summary.csv',index=False)
rows=[]
for _,r in su.iterrows():
 label=('VICReg' if r.objective=='vicreg' else 'MSE-only')+(' + action' if r.action else ', no action')
 rows.append(f'{label} & {int(r.seed)} & {r.mse1:.5f} & {r.mse5:.5f} & {r.mse10:.5f} & {r.vnmse10:.3f} & {r.pred_rank:.2f} & {r.top1:.3f} '+r'\\')
(T/'per_seed_rows.tex').write_text('\n'.join(rows)+'\n')
rows=[]
for _,r in su.iterrows():
 label=('VICReg' if r.objective=='vicreg' else 'MSE')+(' + a' if r.action else ', no a')
 rows.append(f'{label} & {int(r.seed)} & {100*r.geometry:.2f} & {100*r.stiffness:.2f} & {100*r.contact:.2f} & {r.shuffle_change_pct:+.5f} '+r'\\')
(T/'probe_rows.tex').write_text('\n'.join(rows)+'\n')
for obj in ['vicreg','mse']:
 x=su[(su.objective==obj)&su.action&su.seed.isin([42,43])];head[obj]={c:{'mean':float(x[c].mean()),'half_range':float(np.ptp(x[c])/2)} for c in ['mse1','mse5','mse10','vnmse10','pred_rank']}
head['matched_mse10_ratio']=head['vicreg']['mse10']['mean']/head['mse']['mse10']['mean'];head['four_seed_vicreg']=su[(su.objective=='vicreg')&su.action].to_dict('records')
orig=[]
for seed in [42,43]:
 ck=f'vicreg_nocrop_s{seed}';a=pr[(pr.checkpoint==ck)&(pr.intervention=='shuffled_same_time')];b=tg[(tg.checkpoint==ck)&(tg.intervention=='shuffled_same_time')&(tg.horizon==1)]
 m=a.merge(b,on=['episode','t','checkpoint','intervention'],validate='one_to_one');valid=m.tgt_mse>1e-8
 orig.append({'seed':seed,'n':len(m),'pred_mean':float(m.pred_mse.mean()),'pred_median':float(m.pred_mse.median()),'target_median':float(m.tgt_mse.median()),'ratio_median':float((m.pred_mse[valid]/m.tgt_mse[valid]).median()),'ratio_excluded':int((~valid).sum()),'true_error_mean':float(m.err_true_to_tgt_true_h1.mean()),'shuffle_error_pct':float(100*(m.err_alt_to_tgt_true_h1.mean()/m.err_true_to_tgt_true_h1.mean()-1))})
head['original_cf']=orig;(D/'paper_claims.json').write_text(json.dumps(head,indent=2))
# Supplement: all original interventions, with no pooling into primary shuffled claims.
rows=[]
for inter,label in [('shuffled_same_time','Shuffled'),('neutral','Mean action'),('force_reversed','Force reversed'),('force_rotated','Force rotated'),('force_scaled','Force scaled'),('contact_perturbed','Contact shifted')]:
 s=p[(p.intervention==inter)&(p.horizon==1)]
 if len(s)==0:continue
 rows.append(f'{label} & {len(s)} & {s.rms_pos.median()*1e5:.3f} & {s.rms_vel.median()*1e3:.3f} & {100*(s.mse_full==0).mean():.2f} '+r'\\')
(T/'secondary_rows.tex').write_text('\n'.join(rows)+'\n')
print('Regenerated 5 vector figures, per-seed tables, and verified numerical claims.')
print(json.dumps({k:v for k,v in head.items() if k not in ['four_seed_vicreg']},indent=2))
# Single-frame and history probe controls from the fixed exploratory protocol.
obsfile=D/'observability_replay/all_probe_results.csv'
if obsfile.exists():
 ob=pd.read_csv(obsfile)
 fig,axs=plt.subplots(1,2,figsize=(5.5,1.9),layout='constrained')
 for seed,col in [(42,BLUE),(43,ORANGE)]:
  for probe,mark,style in [('linear','o','-'),('mlp','s','--')]:
   b=ob[(ob.family=='jepa_single')&(ob.checkpoint==f'vicreg_nocrop_s{seed}')&(ob.task=='stiffness')&(ob.probe==probe)]
   axs[0].plot(b.t,b.val_acc*100,style,marker=mark,c=col,label=f'{seed} / {probe.upper() if probe=="mlp" else probe}')
 axs[0].axhline(100/3,color=GRAY,ls=':',lw=1);axs[0].set(title='(a) Stiffness from an observed frame',xlabel='Observed time',ylabel='Validation accuracy (%)',ylim=(20,50),xticks=[0,3,5,7,9,12,15]);axs[0].legend(frameon=False,ncol=2,loc='upper left',fontsize=6.5)
 labels=['Concat 0,3','Concat 0,3,6','Mean of 0:15','Final + change'];features=['concat_0_3','concat_0_3_6','mean_pool','final_diff_t15']
 for seed,col in [(42,BLUE),(43,ORANGE)]:
  for probe,mark,dx in [('linear','o',-.10),('mlp','s',.10)]:
   b=ob[(ob.family=='jepa_history')&(ob.checkpoint==f'vicreg_nocrop_s{seed}')&(ob.task=='stiffness')&(ob.probe==probe)].set_index('features')
   axs[1].scatter(np.arange(4)+dx+(seed-42-.5)*.22,b.loc[features].val_acc*100,color=col,marker=mark,s=20)
 axs[1].axhline(100/3,color=GRAY,ls=':',lw=1);axs[1].set(title='(b) Stiffness from latent history',ylabel='Validation accuracy (%)',ylim=(20,50));axs[1].set_xticks(np.arange(4),labels,rotation=15,ha='right')
 for ax in axs:ax.grid(axis='y',alpha=.17)
 save(fig,'observability_probes')
 rows=[]
 for fam in ['jepa_single','jepa_history','raw_single','raw_history']:
  for probe in ['linear','mlp']:
   st=ob[(ob.family==fam)&(ob.probe==probe)&(ob.task=='stiffness')];ge=ob[(ob.family==fam)&(ob.probe==probe)&(ob.task=='geometry')]
   label={'jepa_single':'EMA, single frame','jepa_history':'EMA, history','raw_single':'Raster, single frame','raw_history':'Raster, history'}[fam]
   rows.append(f'{label} & {probe.upper() if probe=="mlp" else "Linear"} & {len(st)} & {100*st.val_acc.min():.1f}--{100*st.val_acc.max():.1f} & {100*ge.val_acc.min():.1f}--{100*ge.val_acc.max():.1f} '+r'\\')
 (T/'observability_rows.tex').write_text('\n'.join(rows)+'\n')
# The exact small array used to redraw the sample observations is packaged.
examples=D/'replay_density_examples.npz'
if examples.exists():
 ar=np.load(examples);fig,axs=plt.subplots(2,3,figsize=(4.7,2.65),layout='constrained')
 for i,ax in enumerate(axs.flat):
  ax.imshow(ar['frames'][i],cmap='gray',vmin=0,vmax=255,interpolation='nearest');ax.axis('off');ax.set_title(f'{"Disk" if i<3 else "Bar"}, E={([18,70,220]*2)[i]}',fontsize=8)
 save(fig,'simulator_examples')
