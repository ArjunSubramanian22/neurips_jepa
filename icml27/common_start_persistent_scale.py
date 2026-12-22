"""Generate paired suffix outcomes from exactly the same simulator snapshot."""
import argparse
from pathlib import Path
import numpy as np
import yaml
from scripts.eval_loss_ablation import environment_from_dict
from scripts.generate_trajectories import MLSMPM2D, apply_action_frames, render_rgb, replay_episode
from scripts.run_intervention_decomposition import _intervene

def branch(sim, snapshot, actions):
    sim.restore(snapshot)
    for action in actions:
        apply_action_frames(sim, action, 1)
    return render_rgb(sim.x, sim.v, sim.cfg.img_size, sim.cfg.render_sigma), sim.x.copy()

def generate(output, seed, start, n):
    if output.exists():
        raise FileExistsError(output)
    if n < 1 or start < 0:
        raise ValueError("invalid episode range")
    spec = environment_from_dict(yaml.safe_load(Path("configs/environments/mpm_persistent_excitation.yaml").read_text()))
    frames, prefixes, suffixes, gaps, pixel_gaps = [], [], [], [], []
    for e in range(start, start + n):
        r = replay_episode(e, dump_seed=seed, episode_length=16, mpm=spec.mpm, hold=8)
        a = r["actions"][:10].astype(np.float32)
        b = np.stack([_intervene(v, "force_scaling") for v in a[5:10]]).astype(np.float32)
        sim = MLSMPM2D(spec.mpm)
        fa, xa = branch(sim, r["snapshots"][5], a[5:10])
        fb, xb = branch(sim, r["snapshots"][5], b)
        if not np.array_equal(fa, r["frames"][10]) or not np.allclose(xa, r["snapshots"][10]["x"], rtol=0, atol=1e-7):
            raise RuntimeError(f"original replay mismatch at episode {e}")
        frames.append(np.stack([r["frames"][0], r["frames"][5], fa, fb]))
        prefixes.append(a[:5])
        suffixes.append(np.stack([a[5:10], b]))
        gaps.append(float(np.sqrt(np.mean(np.sum((xa.astype(np.float64) - xb) ** 2, axis=-1)))))
        pixel_gaps.append(int(np.count_nonzero(fa != fb)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(f, frames=np.stack(frames), prefix=np.stack(prefixes), suffix=np.stack(suffixes), physical_gap=np.array(gaps), pixel_gap=np.array(pixel_gaps), episode=np.arange(start, start+n), seed=np.array(seed), family=np.array("force_scaling"),environment=np.array("mpm_persistent_excitation"))
    print("wrote", output, "n", n, "physical gap range", min(gaps), max(gaps), "pixel-identical", sum(v == 0 for v in pixel_gaps))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n", type=int, default=16)
    args = p.parse_args()
    generate(args.output, args.seed, args.start, args.n)
