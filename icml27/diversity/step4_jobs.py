"""Queue scripts for steps 3-5 of docs/ICML_DIVERSITY_E2_REPAIR.md (exploratory, development seeds).

Design rule: no job waits on another. Each job trains, in order, everything its cells need that
no other job of the same batch trains (train/fit_temporal/plan_eval skip work already DONE), so
two concurrent jobs never train the same run or write the same latent cache.

  narrow(e, s, tag, N):  cells (N,N,1) on val + the narrow-layout goals, (N,64,1) on val
                         -> encoder E_N, dynamics (N,N), (N,64), cost (N,1)
  rich(e, s, tag, N, remedy): cells (64,64,1) on val, (64,N,1) on val + narrow-layout goals,
                         and with remedy (64,Np5,1) on val
                         -> encoder E64, dynamics (64,64), (64,N), (64,Np5), cost (64,1)
  repair(e, s, tag):     the step-3 chain exactly as jobs 085: (1,1,1) on tr1,val and (64,64,64) on val
Narrow-layout goal set: tr1 for N = 1, tr8 for N = 8.
Every job script is a plain zsh file as queue.add writes it; the commands are explore CLI calls.
"""

from icml27.diversity import queue as Q

GOALS_NARROW = {1: "tr1", 8: "tr8"}


def rchain(e, s, tag, cells, goalsets):
    return (f'python3.13 -m icml27.diversity.explore rchain --env {e} --seed {s} --rtag {tag} '
            f'--cells "{cells}" --goalsets {goalsets}')


def narrow(e, s, tag, N=1):
    g = GOALS_NARROW[N]
    return f"x_{e}_r4_{tag}_N{N}_s{s}_a", "\n".join([
        rchain(e, s, tag, f"{N},{N},1", f"val,{g}"),
        rchain(e, s, tag, f"{N},64,1", "val"),
    ])


def rich(e, s, tag, N=1, remedy=True, validity=False):
    """validity: also cell (64,64,64) on val, for the E3b validity check of the 21:58 amendment."""
    g = GOALS_NARROW[N]
    cmds = [rchain(e, s, tag, "64,64,1", "val"), rchain(e, s, tag, f"64,{N},1", f"val,{g}")]
    if remedy:
        cmds.append(rchain(e, s, tag, f"64,{N}p5,1", "val"))
    if validity:
        cmds.append(rchain(e, s, tag, "64,64,64", "val"))
    return f"x_{e}_r4_{tag}_N{N}_s{s}_b", "\n".join(cmds)


def repair(e, s, tag):
    return [(f"x_{e}_repair_{tag}_K1_s{s}", rchain(e, s, tag, "1,1,1", "tr1,val")),
            (f"x_{e}_repair_{tag}_K64_s{s}", rchain(e, s, tag, "64,64,64", "val"))]


def guarded(job, runs, producers):
    """Prefix a job with a guard: wait while a speculative job that trains one of `runs` is pending or
    running, then proceed (the run is reused if DONE, trained by the job itself otherwise)."""
    name, cmd = job
    g = (f"python3.13 -m icml27.diversity.waitfor --runs {' '.join(runs)} --producers {' '.join(producers)} "
         f"--proceed-if-orphan --poll 60")
    return name, g + "\n" + cmd


def pilot_op(op, e, s, k=None, cell=None):
    arg = f" --k {k}" if k is not None else f" --cell {cell}"
    return f"python3.13 -m icml27.diversity.pilot {op} --env {e} --seed {s}{arg}"


def e1_train(s=0):
    """docs/ICML_DIVERSITY_E1_EXPLORATORY.md: training only (original loss), one job per encoder; each
    job trains everything hanging off its encoder. No evaluation: the floor and collapse checks
    come first, then e1_eval."""
    a = [pilot_op("encoder", "e1", s, k=1), pilot_op("dynamics", "e1", s, k="1,1"), pilot_op("cost", "e1", s, k="1,1"),
         pilot_op("dynamics", "e1", s, k="1,64"), pilot_op("cost", "e1", s, k="1,64")]
    b = [pilot_op("encoder", "e1", s, k=64), pilot_op("dynamics", "e1", s, k="64,1"), pilot_op("cost", "e1", s, k="64,1"),
         pilot_op("dynamics", "e1", s, k="64,64"), pilot_op("cost", "e1", s, k="64,64")]
    return [(f"x_e1_train_K1_s{s}", "\n".join(a)), (f"x_e1_train_K64_s{s}", "\n".join(b))]


def e1_eval(s=0):
    cells = ("1,1,1", "64,1,1", "64,64,64", "1,64,64")
    return [(f"x_e1_eval_s{s}", "\n".join(pilot_op("eval", "e1", s, cell=c) for c in cells))]


def add(priority, jobs, gpu=1, mem=3):
    """Write the scripts into Q.QUEUE/pending (the smoke queue when ICML_SMOKE is set)."""
    return [Q.add(priority, name, cmd, gpu=gpu, mem=mem) for name, cmd in jobs]
