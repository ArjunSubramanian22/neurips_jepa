# Goal-equivalent images and physical regret

16 October 2026. This report governs the goal-equivalence pilot. The rule is `PROTOCOL` in `src/goal_equivalence.py`, hashed with the arm XML as `16f4758b8f33a20b933f51eabe4237777b18a5001a81475d94a712408e9588d8`. Development seeds were 10000–10031. Replication seeds 20000–20031 were reserved before those development scores were used to change anything; the replication run used the same code. Arm campaign episodes 0–719 were not used. Checkpoints are the validation-loss `best.pt` files already selected for the arm campaign. No model was trained for this pilot.

The question was whether, under one declared task, goal images that match on the task-relevant state and differ elsewhere change physical regret. Regret is the task distance of the chosen candidate minus the best candidate's task distance. A choice within the equivalence tolerance has regret zero. The tolerance stayed at the predeclared floors: 5 mm and 5 degrees for the object, 0.01 rad for the joints. Rest drift on the timing seeds was far below those floors.

## What was feasible

The candidate library is 16 constant joint holds on a 4 by 4 lattice, for 8 control steps. Horizon 3, the RSSM training window, produced no settled visible object move on any of the four timing seeds. Horizon 8 did. JEPA-style losses here are one-step, so eight-step open-loop scores were stored and the gate did not use them.

An object-task state needs a settled, visible object displacement of at least 2 cm, then three more images with that same object state and arm poses at least 0.3 rad apart. Twenty-nine of 32 development states and 30 of 32 replication states met that bar. The physical oracle's paired regret change was zero on every feasible state, and its sensitivity to a genuinely different object target was 1. The reference goal image is the rendered endpoint of one candidate, so a cost that matches that image can score the reference at zero regret. The paired change is the harm from the other three images.

The arm-task images were built by freezing a joint pose and moving the object. Twenty-nine and 28 states were feasible. The example at seed 10000, `experiments/runs/goal_equivalence_v1/example_goals.png`, shows the problem with that construction: the arm often leaves the frame, so the image does not specify the joints a viewer would need. Robot-color masks were defined on 13 development states and 12 replication states, below the predeclared minimum of 16. That control is reported and is not treated as a passed sample.

## Object task

Task distance is object position in meters. The predeclared increase is a state-cluster mean of at least 0.01 m whose 95% interval lies above zero. Intervals resample states, 10,000 times. Alternate goals, candidates, and seeds are not extra episodes.

Paired regret increase, development then replication, in meters:

| cost | development | replication |
| --- | --- | --- |
| pixel MSE | 0.081 [0.059, 0.107] | 0.110 [0.075, 0.152] |
| MSE seed 42 | 0.080 [0.061, 0.100] | 0.089 [0.071, 0.109] |
| MSE seed 43 | 0.082 [0.064, 0.101] | 0.077 [0.060, 0.096] |
| RSSM seed 42 | 0.101 [0.079, 0.126] | 0.116 [0.093, 0.139] |
| RSSM seed 43 | 0.109 [0.090, 0.129] | 0.131 [0.107, 0.156] |
| VICReg seed 42 | 0.071 [0.053, 0.089] | 0.087 [0.066, 0.111] |
| VICReg seed 43 | 0.080 [0.061, 0.100] | 0.078 [0.060, 0.096] |
| ResNet-18, frozen | 0.101 [0.085, 0.117] | 0.112 [0.094, 0.131] |
| robot color crop | 0.109 [0.087, 0.133] | 0.132 [0.101, 0.169] |
| object bounding-box crop | 0 | 0.001 [0, 0.003] |
| object color mask | 0.002 [0, 0.006] | 0.001 [0, 0.003] |
| privileged object mask | 0 | 0.001 [0, 0.003] |
| physical oracle | 0 | 0 |

Pixel success, the fraction of goal images whose choice landed within 2 cm, was 0.44 and 0.42. The object crop's was 1.00 and 0.97. On development the reference pixel regret was exactly zero and the three alternate images carried the whole increase. RSSM level-2 encodings are the single-frame posterior from the learned initial state, with no goal-generating action. JEPA level-2 encodings use the target encoder for both the candidate and the goal. ResNet-18 is the ImageNet weight, resized to 224, with no fine-tuning. The XML nearest-color mask covered about 0.85 of the segmented object and 0.62 of the segmented arm on the timing states.

The frozen gate calls this an object-task effect in pixel MSE, both MSE seeds, both RSSM seeds, and ResNet-18. The same four families pass on the replication seeds. VICReg passes as well; it was not required. The object crop and the object color mask do not pass the 1 cm rule in either phase. `masks_remove_confirmed` is true. A task-conditioned crop removes the measured failure. That is evaluation evidence. It is not a new masking method.

## Arm task, and why the full gate did not pass

The full label `positive_pilot` also required the object crop, on the arm task, to show a regret increase of at least 0.05 rad. It did the opposite. Development paired change was −1.65 rad [−2.06, −1.15], replication −1.27 rad [−1.87, −0.59]. Mean regret on the reference image was about 3.4 to 3.7 rad, and the alternate object positions lowered it to about 2.1 rad. Success stayed near 0.06 and 0.09, and the chosen candidate changed on every state. The reference object position is a bad distractor for that crop; the other positions are less bad. The predeclared sign was an increase, so `distractor_control` is false in both phases and `positive_pilot_confirmed` is false.

Pixel and the learned arm models do increase arm regret when the object moves: development pixel 0.25 rad [0.09, 0.47], replication 0.61 rad [0.29, 1.01], with both MSE and both RSSM seeds positive in both phases. Frozen ResNet-18 does not: its arm-task paired change is zero and its success is 1. The privileged arm mask is also zero. Those arm-task numbers sit on images that often hide the arm, so they are not a clean specification of joint pose.

Eight-step open-loop paired changes on the object task are consistent with zero or well below 1 cm, while the worst-goal regret of those rollouts is large and their success is often near zero. The rollout is already a poor planner on the reference image. That comparison is outside the trained horizon and is not part of the decision.

## What this does not support

The replicated object-task result is the controlled evaluation in the 16 October reassessment. Full-scene costs, the existing latent costs, and a frozen ImageNet encoder all take an 8 to 13 cm physical penalty for an arm pose the task does not request. An object crop does not. The arm is a simplified planar scene at 64 by 64, the links do not collide, and the pose-relevant control did not pass. A CVPR submission still needs a public manipulation task, goals in which every task-relevant body stays in frame, and either a failure that survives a task-conditioned crop or a benchmark broad enough that the crop result itself is the contribution. This pilot does not supply those. No checkpoint was retrained, and the density-and-velocity MPM results remain a different observation.
