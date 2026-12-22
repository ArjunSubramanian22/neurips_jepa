"""One-shot evaluation of deadline policies, no planner selection."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
from icml27.oracle import (_goal, _execute, _SimWorld, load_protocol, verify_consistency,
                           cem_from, planner_rng, task_distance, oracle_propose)
from icml27.control import _numpy_encode, _current_frame, _jepa_rollout, learned_propose, load_model_from_checkpoint

OUT = Path("reports/icml27/test_goals")
SEEDS = tuple(range(120,124))+tuple(range(70100,70116))
PLAN = dict(seeds=SEEDS,roles=["final"]*4+["extension"]*16,
    criteria="Frozen v2 readiness and success. Retain all exclusions. No selection.",
    primary="Paired success difference remaining minus fixed, true dynamics, all ready tasks, cluster by reset seed. Also show panels separately.",
    secondary="Progress. Remaining MSE and VICReg 42-46 and noaction 42. All use first CEM config, same planner_rng(6).",
    script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

@torch.no_grad()
def trial(job):
    name,train_seed=job[:2]
    torch.set_num_threads(1)
    p=load_protocol()
    assert p["splits"]["final"]==list(SEEDS[:4])
    _,spec,mu,std=verify_consistency(p)
    cem=cem_from(p,p["cem_grid"][0])
    assert (cem["population"],cem["n_iterations"],cem["horizon"])==(24,3,6)
    cpu=torch.device("cpu")
    if train_seed:
        model,cfg=load_model_from_checkpoint(Path(f"outputs/mpm_high_runs/{name}_s{train_seed}/last.pt"),cpu)
        assert cfg.training.seed==train_seed
        rollout=_jepa_rollout(model,cpu)
    for task,seed in job[2:] if len(job)>2 else [(t,s) for s in SEEDS for t in p["tasks"]]:
        out=OUT/f"{name}_{train_seed}_{task}_{seed}.json"
        if out.exists():
            continue
        g=_goal(p,spec,task,seed)
        rng=planner_rng(seed,task,6)
        if train_seed and g["goal_status"]=="ready":
            target=_numpy_encode(model,g["goal_frame"],cpu,target=True)
        steps=[]
        def propose(warm):
            h=6 if name=="fixed" else 6-len(steps)
            c=dict(cem,horizon=h)
            init=None if warm is None else warm[:h]
            if train_seed:
                cur=_numpy_encode(model,_current_frame(g),cpu,target=False)
                item=learned_propose(cur,target,rollout,c,rng,init,action_mean=mu,action_std=std)
            else:
                item=oracle_propose(_SimWorld(g["sim"]),lambda w:task_distance(task,w.sim.x,g["goal_positions"],g["region"]),c,rng,init)
            steps.append(h)
            return item
        row=_execute(g,propose,p)
        if row["error"]:
            raise RuntimeError(row)
        data=dict(controller=name,training_seed=train_seed,task=task,seed=seed,horizons=steps,**row)
        tmp=out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(out)
        print(out,row["status"],flush=True)

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    freeze=OUT/"freeze.json"
    payload=json.dumps(PLAN,indent=2)
    if not freeze.exists():
        freeze.write_text(payload)
    assert freeze.read_text()==payload
    jobs=[(name,0,(t,s)) for s in SEEDS for t in load_protocol()["tasks"] for name in ("remaining","fixed")]
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(trial,jobs))

