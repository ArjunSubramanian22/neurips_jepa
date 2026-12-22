from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, numpy as np, hashlib, json, time
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
ROOT=args.repo.resolve()
sys.path.insert(0,str(ROOT))
from scripts.generate_trajectories import MLSMPM2D,MPMConfig,sample_geometry,episode_class_geom,episode_rng_seed,GEOMETRIES,STIFFNESS_E,apply_action_frames,render_rgb
A=np.load(ROOT/'outputs/physics_mpm/actions.npy')
def episode(e):
 ci,gi=episode_class_geom(e);sim=MLSMPM2D(MPMConfig());rng=np.random.default_rng(episode_rng_seed(0,e));sim.reset(sample_geometry(GEOMETRIES[gi],sim.cfg.particle_spacing,rng),STIFFNESS_E[ci]);frames=[render_rgb(sim.x,sim.v,64,sim.cfg.render_sigma)]
 for a in A[e]:
  apply_action_frames(sim,a,1);frames.append(render_rgb(sim.x,sim.v,64,sim.cfg.render_sigma))
 return e,np.stack(frames)
if __name__=='__main__':
 out=args.out;out.mkdir(exist_ok=True);obs=np.empty((2000,16,3,64,64),np.uint8);t=time.time()
 with ProcessPoolExecutor(max_workers=6) as pool:
  for k,(e,f) in enumerate(pool.map(episode,range(2000),chunksize=40)):
   obs[e]=f
   if k%400==0: print(k,round(time.time()-t,1),flush=True)
 np.save(out/'observations.npy',obs)
 import shutil
 for n in ('actions.npy','stiffness_labels.npy','stiffness_values.npy','geometry_labels.npy'):shutil.copy2(ROOT/'outputs/physics_mpm'/n,out/n)
 hashes={p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in out.glob('*.npy')}
 print(hashes,flush=True);(out/'replay_provenance.json').write_text(json.dumps({'method':'Original initial-state RNG seed and supplied recorded actions; Linux NumPy replay. Original observation tensor absent from upload.','hashes':hashes,'original_observations_sha256':'ee3fe0fedfc65b690c5de5526a4a434a5dc3a44ee9f9064da7317b5f4cb0759f','numpy_version':np.__version__,'seconds':time.time()-t},indent=2))
