from icml27.mechanism import OUT, Path, cache, evaluate, torch

torch.set_num_threads(2)
(OUT / "fresh").mkdir(exist_ok=True)
x, a = cache(True)
for seed in range(42, 47):
    for model in ("jepa", "mse"):
        evaluate(Path(f"outputs/mpm_high_runs/{model}_s{seed}/last.pt"), x, a, True)
