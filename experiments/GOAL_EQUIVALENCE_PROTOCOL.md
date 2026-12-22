# Goal-equivalence protocol

The question is whether, under one declared task, goal images that agree on the task-relevant state and disagree on the irrelevant state change physical regret. A changed action is not a failure when the outcome stays within the task tolerance.

This file states the rule. The executable specification is `PROTOCOL` in `src/goal_equivalence.py`. A run is valid only when its `protocol_hash` matches that specification and the arm XML hashed with it. Measured rest drift may raise a tolerance up to a cap. It does not lower one. Timing-state regrets are not saved by the probe and are not a reason to edit the rule.

Development seeds are 10000–10031. Replication seeds are 20000–20031. Arm campaign seeds 0–719 are excluded. The replication phase runs only if the development gate sets `run_replication`, and it uses the same code. The offscreen renderer discards its first frame; identity checks after that discard are exact.

The task horizon is the smallest of 8 and 15 steps at which all four timing seeds produce both equivalence classes. A goal image is visibly different when at least 1% of pixels change by 32 levels or more. Horizon 3 is recorded only as a support check. JEPA-style checkpoints were trained for one transition and the RSSM window contains three, so open-loop scores at the task horizon are stored and the gate ignores them. The gate uses visual costs on real rendered endpoints.

Regret is in meters for the object position and in radians for the arm joints. The object increase must be at least 1 cm, and the arm increase at least 0.05 rad, with a state-cluster 95% interval above zero. A learned family counts only when both seeds pass. At least two of pixel MSE, MSE, RSSM, and a frozen ResNet-18, when that encoder loads, must pass. VICReg is reported and cannot by itself open the gate. Task crops and color masks are the simple baselines. Segmentation is privileged. Positive development is not a confirmation; that requires the same families on the reserved seeds.
