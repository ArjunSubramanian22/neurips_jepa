# Prior-work check on the working claim (24 December 2026)

**Claim checked:** "Diversifying only the encoder can hurt unless the downstream parts are diversified too."

This includes frozen or pretrained encoders with narrow downstream data, in world models, robotics and offline RL. It extends `docs/ICML_DIVERSITY_PRIOR_MISMATCH.md`, which found no paper crossing encoder and dynamics diversity.

**How the sources were read:**
- Schneider et al. and Jones et al. were read through a fetch agent that saw about the first 40,000 characters of each verbatim and a summary of the rest. Claims from the rest are marked "summary".
- Every other entry is from abstracts or search snippets unless marked otherwise.
- **Everything below must be verified in the paper itself before it is cited.**

## Closest papers

| Paper | What it already shows | Does it make our claim? |
|---|---|---|
| Schneider et al., NeurIPS 2024, *The Surprising Ineffectiveness of Pre-Trained Visual Representations for Model-Based RL* ([2411.10175](https://arxiv.org/abs/2411.10175)) | In DreamerV3 and TD-MPC2, frozen pretrained encoders with dynamics, reward and policy trained on task data are **not better, often worse, out of distribution than an encoder learned from scratch**. In-distribution autoencoders are also worse (§4.2, Fig. 4). "Data diversity and network architecture are the most important contributors to OOD generalization": a post-hoc grouping of pretrained models by their pretraining data, not a controlled experiment (§4.3, summary). The dynamics error of pretrained-encoder models is comparable to scratch, and the reward model is suspected instead (§4.4, summary). The shifts are visual only. | **Closest antecedent for "an encoder trained elsewhere can hurt with downstream heads trained on task data".** It never varies the diversity of the downstream (dynamics, reward) data, and it never shows downstream diversity removing the gap |
| Jones et al. 2025, *Pre-trained Visual Representations Generalize Where it Matters in MBRL* ([2509.12531](https://arxiv.org/abs/2509.12531)) | Replicates Schneider's penalty under mild shifts. Under hard visual shifts, pretrained encoders generalize far better than scratch, and partial fine-tuning is best | Opposite direction under hard shifts. Downstream diversity is not varied |
| Hansen et al., ICML 2023, *On Pre-Training for Visuo-Motor Control* ([2212.05749](https://arxiv.org/abs/2212.05749)) | A from-scratch encoder with augmentation is competitive with frozen pretrained encoders. The gap is attributed to the domain gap, and fine-tuning alleviates it | An "encoder trained elsewhere vs in-domain" result; no downstream-diversity factor |
| Dasari et al., CoRL 2023, *An Unbiased Look at Datasets for Visuo-Motor Pre-Training* ([2310.09289](https://arxiv.org/abs/2310.09289)) | The pretraining image distribution matters more than size or diversity. In-domain robot data (RoboNet) is not best | About encoder pretraining data only |
| Burns et al., 2025, *What Makes Pre-Trained Visual Representations Successful for Robust Manipulation?* ([2312.12444](https://arxiv.org/abs/2312.12444)) | Emergent segmentation predicts which pretrained encoders generalize under visual shift | Encoder property, not downstream diversity |
| Wang et al., ICML 2021, *Instabilities of Offline RL with Pre-Trained Neural Representation* ([2103.04947](https://arxiv.org/abs/2103.04947)) | With pretrained features, offline RL amplifies errors except under very mild distribution shift | Narrow downstream data with a fixed representation; no comparison of encoder diversity |
| Zhao et al. 2025, *Efficient RL by Guiding World Models with Non-Curated Data* ([2502.19544](https://arxiv.org/abs/2502.19544)) | World-model pretraining struggles when downstream data are narrow. Fine-tuning the encoder, decoder and dynamics all matter (snippet) | Pretrain/fine-tune setting; no factorial crossing |
| Kumar et al., ICLR 2022 ([2202.10054](https://arxiv.org/abs/2202.10054)) | A narrowly trained head changes features only in the span of the training data; out-of-distribution behaviour is set elsewhere | A general mechanism for classifiers. Our negative test (`docs/ICML_DIVERSITY_THEORY.md` §6) shows this subspace version does not explain our harm |
| Sobal et al., PLDM ([2502.14819](https://arxiv.org/abs/2502.14819)) | Joint data diversity helps a JEPA planner generalize to new mazes | Joint only; no component crossing |
| Fang et al. ([2612.06637](https://arxiv.org/abs/2612.06637)); Srivastava et al. ([2611.19621](https://arxiv.org/abs/2611.19621)); Terver et al. ([2512.24497](https://arxiv.org/abs/2512.24497)); DINO-WM ([2411.04983](https://arxiv.org/abs/2411.04983)) | Frozen encoders with learned predictors. Fang blames the goal cost, not the dynamics. Srivastava says their findings do not extend to unseen layouts. Terver varies data quantity only. DINO-WM trains across layouts jointly | None crosses encoder and downstream diversity |

## Verdict

**I did not find the claim published as a controlled result.** It is close to established findings and must be framed against them.

**Already known:**
- An encoder trained elsewhere (pretrained, frozen) can do worse out of distribution than one learned on the task. Schneider et al. show this for MBRL, Hansen et al. for visuo-motor control.
- It can also do better (Jones et al., under hard shifts).
- Fixed representations with narrow downstream data fail under shift (Wang et al.).
- Joint diversity helps (PLDM).

**What would be new:**
1. A **controlled, within-environment factorial at fixed total data** that varies encoder, dynamics and cost diversity separately, over layout or geometry shifts rather than visual ones. It would show that more encoder diversity alone lowers held-out success, and that diversifying the downstream parts removes the loss.
2. **Locating the harm by component swaps** (true dynamics; cost data matched in both arms). In our pilot the location varies by seed: dynamics in seed 0, mostly cost in seed 1, pending the E1_D1_C64 swaps. Schneider et al. suspect the reward model but do not swap components.
3. A **negative mechanism test:** a coverage or null-space account does not explain the size of the harm, while distance to the downstream training data does.

**Risk to the framing.** A reviewer can read our result as "Schneider et al. within one environment". The defence is the factorial crossing and the rescue by downstream diversity, which none of these papers tests. **The claim currently rests on one environment (E3b) and two development seeds.** E2 has not yet tested it under the repaired loss.

**Not read in full:** AdaJEPA (2606.32026), JEPA-TTT (2610.00722), Zhao et al. (2502.19544), and the sections of Schneider and Jones that only the summary covered. Re-run this search before the abstract deadline.
