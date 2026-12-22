"""Audit supplied final checkpoints on a separately identified recorded-action replay.
No model training. Probes fit on episodes 0:1800; every reported error uses 1800:2000.
"""
import argparse,sys,json,time,hashlib
from pathlib import Path
import numpy as np
import torch

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 sys.path.insert(0,str(args.repo.resolve()))
 from src.config import ModelConfig
 from src.models.ac_jepa import ACJEPA
 from src.eval import effective_rank,linear_probe_over_horizon,contact_classes
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 obs=np.load(args.data/'observations.npy',mmap_mode='r');raw=torch.from_numpy(np.load(args.data/'actions.npy'))
 mean=raw[:1800].reshape(-1,4).mean(0);std=raw[:1800].reshape(-1,4).std(0,unbiased=False).clamp_min(1e-6);a=(raw-mean)/std
 label={n:torch.from_numpy(np.load(args.data/(n+'_labels.npy'))) for n in ['geometry','stiffness']};label['contact']=contact_classes(raw[:,:10])
 paths=[('vicreg_action_s42','outputs/vicreg_nocrop/last.pt'),('vicreg_action_s43','outputs/vicreg_nocrop_seed43/last.pt'),('vicreg_noaction_s42','outputs/no_action/last.pt'),('vicreg_noaction_s43','outputs/vicreg_nocrop_noaction_seed43/last.pt')]
 paths +=[(f'vicreg_{act}_s{s}',f'results/reviewer_strengthening/05_more_seeds/vicreg_{act}_s{s}/last.pt') for s in [44,45] for act in ['action','noaction']]
 paths +=[(f'mse_action_s{s}',f'results/reviewer_strengthening/06_corrected_objective/mse_action_s{s}/last.pt') for s in [42,43]]
 permutations=[]
 for t in range(15):
  rng=np.random.default_rng(1009*t);pr=rng.permutation(200);stuck=np.where(pr==np.arange(200))[0]
  if len(stuck)==1:
   j=0 if stuck[0]!=0 else 1;pr[stuck[0]],pr[j]=pr[j],pr[stuck[0]]
  elif len(stuck)>1:pr[stuck]=np.roll(pr[stuck],1)
  permutations.append(torch.from_numpy(pr))
 @torch.no_grad()
 def encode(model,frames,target=False):
  out=[]
  for j in range(0,len(frames),64):
   x=torch.from_numpy(np.array(frames[j:j+64],copy=True)).float()/255
   out.append(model.encode(x,target=target))
  return torch.cat(out)
 rows=[]
 for name,rel in paths:
  dest=args.out/(name+'.json')
  if dest.exists():rows.append(json.loads(dest.read_text()));continue
  t0=time.time();ck=args.repo/rel;d=torch.load(ck,map_location='cpu',weights_only=True);cfg=d['config']
  assert d['epoch']==200 and cfg['data']['crop_scale_min']==1.0
  model=ACJEPA(ModelConfig(**cfg['model']));model.load_state_dict(d['model']);model.eval()
  print('Evaluating',name,flush=True)
  z0=encode(model,obs[:,0]);zv=encode(model,obs[1800:,:15].reshape(-1,3,64,64)).reshape(200,15,128)
  zt=encode(model,obs[1800:,1:].reshape(-1,3,64,64),True).reshape(200,15,128)
  with torch.no_grad():
   pred=model.rollout(z0,a[:,:10]);pv=pred[1800:];tv=zt[:,:10]
   err=(pv-tv).square().mean(-1);per=err.mean(0).tolist();var=tv.var(0,unbiased=False).mean(-1);vn=err.mean(0)/var
   true=model.predictor(zv.reshape(-1,128),a[1800:].reshape(-1,4)).reshape(200,15,128)
   alt_a=torch.stack([a[1800:][pr,t] for t,pr in enumerate(permutations)],1)
   alt=model.predictor(zv.reshape(-1,128),alt_a.reshape(-1,4)).reshape(200,15,128)
   neut=model.predictor(zv.reshape(-1,128),torch.zeros_like(alt_a).reshape(-1,4)).reshape(200,15,128)
   err_true=(true-zt).square().mean(-1);err_alt=(alt-zt).square().mean(-1);pm=(true-alt).square().mean(-1)
   en=(neut-zt).square().mean(-1)
   cf={}
   for subset,idx in [('all',list(range(15))),('change',[3,6,9,12]),('t0',[0])]:
    e=err_true[:,idx].double();s=err_alt[:,idx].double();cf[subset]={'n_episodes':200,'n_transitions':200*len(idx),'true_mse':e.mean().item(),'shuffled_mse':s.mean().item(),'shuffle_error_change_pct':100*(s.mean()/e.mean()-1).item(),'pred_mse_mean':pm[:,idx].mean().item(),'pred_mse_median':pm[:,idx].median().item(),'neutral_error_change_pct':100*(en[:,idx].double().mean()/e.mean()-1).item()}
   rank={'pred':effective_rank(pv),'target':effective_rank(tv)}
  probes={}
  for n,c in [('geometry',2),('stiffness',3),('contact',4)]:
   torch.manual_seed(0)
   probes[n]=linear_probe_over_horizon(pred[:1800],pred[1800:],label[n][:1800],label[n][1800:],c,epochs=80,lr=.01,device=torch.device('cpu'))
  np.savez_compressed(args.out/(name+'_per_episode.npz'),rollout_mse=err.numpy(),true_mse=err_true.numpy(),shuffle_mse=err_alt.numpy(),pred_delta=pm.numpy(),neutral_mse=en.numpy())
  row={'name':name,'checkpoint':rel,'checkpoint_sha256':hashlib.file_digest(ck.open('rb'),'sha256').hexdigest(),'epoch':200,'config':cfg,'evaluation_scope':'recorded-action Linux replay; held-out episodes 1800:2000','rollout_mse':per,'vn_mse':vn.tolist(),'target_variance':var.tolist(),'effective_rank':rank,'counterfactual':cf,'probes':probes,'seconds':time.time()-t0,'torch':torch.__version__,'numpy':np.__version__}
  dest.write_text(json.dumps(row,indent=2));rows.append(row)
  print(name,'MSE', [round(per[k],6) for k in [0,4,9]],'rank',round(rank['pred']['participation_ratio'],3),'CF%',cf['change']['shuffle_error_change_pct'],'seconds',round(row['seconds'],1),flush=True)
 (args.out/'completed_evaluation.json').write_text(json.dumps({'data_provenance':json.loads((args.data/'replay_provenance.json').read_text()),'runs':rows},indent=2))
if __name__=='__main__':main()
