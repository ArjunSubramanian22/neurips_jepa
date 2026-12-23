"""Development comparison of one calibrated policy switch with fixed and threshold controls."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from icml27.decision_calibration import advantage, fit, save_csv, terminal_return
from icml27.planning_diagnosis import MatchedSearch, make_domain, mean_square

OUT = Path("reports/icml27/single_switch")
FIXED = ("model", "retrieval", "empirical", "waypoint")
TRIGGERS = ("elapsed", "model_margin", "bank_distance")
ARMS = (*FIXED, *TRIGGERS, "calibrated")
FEATURES = (
    *TRIGGERS,
    "empirical_margin",
    "model_gap",
    "goal_distance",
    "local_disagreement",
)
SPLITS = {
    "room": (range(99000, 99064), range(99100, 99196)),
    "push": (range(99300, 99364), range(99400, 99496)),
}
THRESHOLDS = {"room": 16, "push": 10}
DIRECTIONS = {"room": ("retrieval", "model"), "push": ("model", "retrieval")}


def split(name, pilot):
    calibration, assessment = SPLITS[name]
    if pilot:
        return range(calibration.start - 2, calibration.start), range(
            assessment.start - 2, assessment.start
        )
    return calibration, assessment


def grouped_cost(sequences, values, count):
    first = np.full(count, np.inf)
    np.minimum.at(first, sequences[:, 0], values)
    assert np.isfinite(first).all()
    return first


class SwitchTrial:
    def __init__(self, domain, seed, horizons):
        self.search = MatchedSearch(domain, seed)
        self.trial = self.search.trial
        self.seed = seed
        self.horizons = horizons
        self.incumbent, self.alternative = DIRECTIONS[domain.name]
        self.cache = {}

    def proposals(self, obs, stage):
        key, z = self.search.state(obs)
        lookup = (key, stage)
        if lookup not in self.cache:
            local, retrieved, local_data = self.trial.choices(obs)
            ids, (model, empirical) = self.search.search(
                obs, self.horizons["model"], self.seed, stage
            )
            n = len(self.trial.commands)
            model_first = grouped_cost(ids, model, n)
            memory_first = grouped_cost(ids, empirical, n)
            model_action = int(ids[model.argmin(), 0])
            memory_ids, memory_cost = self.search.search(
                obs, self.horizons["empirical"], self.seed, stage
            )
            actions = {
                "model": model_action,
                "retrieval": retrieved,
                "waypoint": local,
                "empirical": int(memory_ids[memory_cost[1].argmin(), 0]),
            }
            old, new = actions[self.incumbent], actions[self.alternative]
            scale = self.search.domain.scale
            margin = (model_first[old] - model_first[new]) / max(
                np.ptp(model_first), 1e-8
            )
            memory_margin = (memory_first[old] - memory_first[new]) / max(
                np.ptp(memory_first), 1e-8
            )
            bank_distance = float(local_data[4]) * (
                1 if self.alternative == "model" else -1
            )
            model_gap = float(
                np.diff(np.sort(model_first)[:2]).item()
                / max(np.ptp(model_first), 1e-8)
            )
            feat = np.array(
                [
                    stage / (self.trial.budget - 1),
                    margin,
                    bank_distance,
                    memory_margin,
                    model_gap,
                    float(mean_square(z, self.trial.goal) / scale),
                    local_data[5],
                ]
            )
            assert np.isfinite(feat).all()
            self.cache[lookup] = (actions, feat)
        return self.cache[lookup]

    def follow(self, mode, reg=None, thresholds=None, prefix=()):
        obs = self.trial.restart()
        rows = []
        for i in prefix:
            obs, state = self.trial.step(i)
        switched = False
        for stage in range(len(prefix), self.trial.budget):
            actions, feat = self.proposals(obs, stage)
            different = actions[self.incumbent] != actions[self.alternative]
            value = 0.0
            active = mode
            if mode not in FIXED:
                if mode == "calibrated":
                    value = advantage(feat, reg)
                    request = value > 0
                else:
                    value = float(feat[FEATURES.index(mode)])
                    request = value >= thresholds[mode]
                did_switch = different and request and not switched
                switched |= did_switch
                active = self.alternative if switched else self.incumbent
            else:
                did_switch = False
            action = actions[active]
            obs, state = self.trial.step(action)
            error = self.trial.loss(state)
            rows.append(
                [
                    stage,
                    active,
                    action,
                    *[actions[a] for a in FIXED],
                    error,
                    int(did_switch),
                    value,
                    *feat,
                ]
            )
            if error < self.trial.threshold:
                break
        return rows

    def calibration(self):
        initial = self.follow(self.incumbent)
        base = initial[-1][7]
        trajectory = [row[2] for row in initial]
        results = []
        for row in initial:
            stage = row[0]
            if row[3] == row[4]:
                continue
            switched = self.follow(self.alternative, prefix=trajectory[:stage])
            assert switched[0][2] != trajectory[stage]
            err = switched[-1][7]
            gain = terminal_return(err, self.trial.threshold) - terminal_return(
                base, self.trial.threshold
            )
            results.append([self.seed, stage, base, err, gain, *row[10:]])
        return base, results


def choose_thresholds(branches, episodes, threshold):
    cutoffs = {}
    scores = []
    for name in TRIGGERS:
        values = (
            np.unique(np.quantile(branches[name], np.linspace(0, 1, 9)))
            if len(branches)
            else []
        )
        for cutoff in [*values, np.inf]:
            fire = (
                branches[branches[name] >= cutoff]
                .sort_values(["seed", "stage"])
                .drop_duplicates("seed")
            )
            error = episodes.baseline_error.copy()
            error.loc[fire.seed] = fire.set_index("seed").switch_error
            scores.append(
                [name, cutoff, int((error < threshold).sum()), error.mean(), len(fire)]
            )
        eligible = [r for r in scores if r[0] == name]
        cutoffs[name] = float(max(eligible, key=lambda r: (r[2], -r[3], r[1]))[1])
    return cutoffs, pd.DataFrame(
        scores, columns=["trigger", "threshold", "successes", "mean_error", "switches"]
    )


def frozen_settings(folder, cal, name, domain, horizons):
    frozen = folder / "fit.json"
    if frozen.exists():
        info = json.loads(frozen.read_text())
        assert list(cal) == info["seeds"] and horizons == info["horizons"]
        assert list(FEATURES) == info["features"]
        model = (
            tuple(np.asarray(item) for item in info["regression"])
            if info["regression"]
            else None
        )
        triggers = {
            k: float(v) if v is not None else np.inf
            for k, v in info["thresholds"].items()
        }
        return model, triggers
    rows, episodes = [], []
    for seed in cal:
        begin = perf_counter()
        test = SwitchTrial(domain, seed, horizons)
        base, branches = test.calibration()
        rows.extend(branches)
        episodes.append(
            [
                seed,
                base,
                len(branches),
                test.trial.physical_commands,
                perf_counter() - begin,
            ]
        )
        print(name, "calibration", seed, len(branches), flush=True)
    data = pd.DataFrame(
        rows,
        columns=[
            "seed",
            "stage",
            "baseline_error",
            "switch_error",
            "advantage",
            *FEATURES,
        ],
    )
    results = pd.DataFrame(
        episodes,
        columns=["seed", "baseline_error", "branches", "physical_commands", "seconds"],
    )
    model = fit(data, FEATURES)
    thresholds, audit = choose_thresholds(
        data, results.set_index("seed"), THRESHOLDS[name]
    )
    save_csv(folder / "calibration.csv", data)
    save_csv(folder / "calibration_goals.csv", results)
    save_csv(folder / "threshold_sweep.csv", audit)
    info = {
        "seeds": list(cal),
        "features": list(FEATURES),
        "horizons": horizons,
        "regression": [item.tolist() for item in model] if model is not None else None,
        "thresholds": {k: v if np.isfinite(v) else None for k, v in thresholds.items()},
    }
    tmp = frozen.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    tmp.replace(frozen)
    return model, thresholds


@torch.no_grad()
def run(name, pilot, start_at=None, end_before=None):
    cal, val = split(name, pilot)
    folder = OUT / name / "pilot" if pilot else OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    domain = make_domain(name)
    torch.set_num_threads(2)
    scores = pd.read_csv(Path(f"reports/icml27/stage1/search/{name}/summary.csv"))
    horizons = scores.groupby("arm", sort=False).horizon.first().to_dict()
    model, thresholds = frozen_settings(folder, cal, name, domain, horizons)
    print(name, "frozen", thresholds, flush=True)
    for seed in val:
        if start_at is not None and seed < start_at:
            continue
        if end_before is not None and seed >= end_before:
            break
        path = folder / f"{seed}.csv"
        oracle_path = folder / f"{seed}_oracle.csv"
        if path.exists() and (pilot or oracle_path.exists()):
            continue
        task = SwitchTrial(domain, seed, horizons)
        frames = []
        for arm in ARMS:
            begin = perf_counter()
            trace = task.follow(arm, model, thresholds)
            frame = pd.DataFrame(
                trace,
                columns=[
                    "stage",
                    "active",
                    "action",
                    *FIXED,
                    "error",
                    "switch",
                    "score",
                    *FEATURES,
                ],
            )
            frames.append(
                frame.assign(seed=seed, arm=arm, seconds=perf_counter() - begin)
            )
        save_csv(path, pd.concat(frames, ignore_index=True))
        if not pilot:
            baseline, branches = task.calibration()
            best = min([baseline] + [row[3] for row in branches])
            gate = frames[-1].error.iloc[-1]
            assert best <= gate + 1e-8
            save_csv(
                oracle_path,
                pd.DataFrame(
                    [[seed, baseline, best, len(branches)]],
                    columns=["seed", "incumbent_error", "oracle_error", "branches"],
                ),
            )
        print(
            name,
            "assessment",
            seed,
            *[round(f.error.iloc[-1], 2) for f in frames],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=SPLITS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--start-at", type=int)
    parser.add_argument("--end-before", type=int)
    args = parser.parse_args()
    run(args.name, args.pilot, args.start_at, args.end_before)
