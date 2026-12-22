"""Read-only inventory and independent checks of historical data."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from icml27.visual import OUT


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    files = []
    for p in sorted(Path(".").rglob("*")):
        if (
            p.is_symlink()
            or not p.is_file()
            or any(
                x in p.parts for x in (".git", "__pycache__", "icml27", ".pytest_cache")
            )
        ):
            continue
        row = dict(path=str(p), size=p.stat().st_size, sha256=sha(p))
        if p.suffix in (".md", ".tex", ".py", ".yaml", ".bib"):
            s = p.read_text(errors="replace")
            row.update(
                lines=len(s.splitlines()),
                flags=",".join(
                    re.findall(
                        r"(?i)\b(?:CVPR|ICML|NeurIPS|NOT_RUN|FAILED|unsupported|held-out)\b",
                        s,
                    )[:10]
                ),
            )
        files.append(row)
    df = pd.DataFrame(files)
    df.to_csv(OUT / "inventory.csv", index=False)
    print(len(files), df["size"].sum())
    configs = {}
    for f in df.path:
        if re.fullmatch(
            r"outputs/(mpm_high_runs|mujoco_arm_runs|mujoco_arm_campaign_runs)/[^/]+/last.pt",
            f,
        ):
            d = torch.load(f, weights_only=False, map_location="meta")
            configs[f] = dict(epoch=d["epoch"], config=d["config"])
    (OUT / "historical_configs.json").write_text(json.dumps(configs, indent=1))
    print(len(configs), "configs")
    base = Path("experiments/runs")
    canon = pd.DataFrame(
        json.loads((base / "canonical_counterfactual/headline.json").read_text())[
            "rows"
        ]
    )
    keys = ["regime", "model", "protocol", "horizon"]
    cols = ["cosine", "response_ratio"]
    for name in ("mpm_high_test_final", "mpm_high_multih"):
        data = pd.read_csv(
            base / name / "branch_rows_physindex_v2.csv", low_memory=False
        )
        assert not data.duplicated(keys + ["seed", "episode", "branch_time"]).any()
        data.loc[data.cosine_status != "ok", "cosine"] = np.nan
        ep = data.groupby(keys + ["seed", "episode"])[cols].median()
        med = ep.groupby(keys + ["seed"]).median().groupby(keys).median()
        ref = canon.set_index(keys).loc[med.index, cols]
        np.testing.assert_allclose(
            med.to_numpy(), ref.to_numpy(dtype=float), atol=1e-10, equal_nan=True
        )
        med.to_csv(OUT / f"{name}.csv")
        print(name, len(data), "all medians verified")
        if name.endswith("final"):
            assert data.episode.nunique() == 180
            for fam, prefix in [
                ("vicreg_action", "jepa"),
                ("mse_action", "mse"),
                ("rssm", "rssm"),
                ("vicreg_noaction", "noaction"),
            ]:
                for seed in range(42, 47):
                    path = f"outputs/mpm_high_runs/{prefix}_s{seed}/last.pt"
                    assert configs[path]["epoch"] == 200
                    assert set(
                        data.query("model==@fam and seed==@seed").checkpoint_sha256
                    ) == {df[df.path == path].sha256.iloc[0]}, fam
    a = pd.read_csv(base / "arm_campaign_v2/test_once/rows.csv")
    assert a.episode.nunique() == 120
    a.groupby(["model", "checkpoint", "horizon", "seed"])[cols].median().groupby(
        ["model", "checkpoint", "horizon"]
    ).median().to_csv(OUT / "arm.csv")
    print("arm", len(a))


if __name__ == "__main__":
    main()
