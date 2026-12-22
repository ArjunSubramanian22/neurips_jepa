"""Separate physical candidate bank, restricted to the first CEM population."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from icml27.oracle import _goal,_SimWorld,task_distance,cem_from,planner_rng,load_protocol,verify_consistency
from icml27.control import _current_frame
from src.planning import cem_plan_sequence

BANK=Path("outputs/icml27/candidate_bank")
SEEDS=range(73000,73064)

def sample(cem,seed,task):
    capture=[]
    def cost(x):
        capture.append(x.copy())
        return np.zeros(len(x))
    cem_plan_sequence(cost,**dict(cem,n_iterations=1),rng=planner_rng(seed,task,6))
    assert len(capture)==1 and capture[0].shape==(24,6,4)
    return capture[0]

def collect(seed):
    p=load_protocol()
    _,spec,mu,std=verify_consistency(p)
    cem=cem_from(p,p["cem_grid"][0])
    for task in p["tasks"]:
        dest=BANK/f"{seed}_{task}.npz"
        if dest.exists():
            continue
        g=_goal(p,spec,task,seed)
        data=dict(seed=seed,task=task,status=g["goal_status"],initial=g["initial_distance"])
        if g["goal_status"]=="ready":
            w=_SimWorld(g["sim"])
            x=_current_frame(g)
            start=w.snapshot()
            acts=sample(cem,seed,task)
            images=[]
            costs=[]
            for plan in acts:
                w.restore(start)
                assert np.array_equal(_current_frame(g),x)
                for j,a in enumerate(plan):
                    w.step_action(a)
                    if j in (2,5):
                        images.append(_current_frame(g))
                costs.append(task_distance(task,w.sim.x,g["goal_positions"],g["region"]))
            assert np.isfinite(costs).all()
            data.update(x=x,goal=g["goal_frame"],images=np.stack(images),cost=costs,actions=acts,mu=mu,std=std)
        tmp=dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**data)
        tmp.replace(dest)
        print(seed,task,g["goal_status"],flush=True)

if __name__=="__main__":
    BANK.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(collect,SEEDS))
