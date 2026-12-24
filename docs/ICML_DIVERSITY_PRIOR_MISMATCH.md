# Prior work: does a diverse encoder hurt when dynamics data is narrow?

Checked 24 December 2026, while the pilot was finishing. This is a search, not a proof of absence. Every source below must be re-read by a human before it is cited.

## Searches

Web searches (four), then a full-text read of the four closest papers. The HTML was cut partway for papers 1, 3 and 4 (the reader saw about the first 40k characters; the rest came from the fetch tool's summary). Paper 2 was read through its conclusion.

## Closest papers and what they show

| Paper | Varies encoder data diversity? | Varies dynamics data diversity? | Crossed? | Shows diverse-encoder harm with narrow dynamics? |
|---|---|---|---|---|
| Schneider et al., *The Surprising Ineffectiveness of Pre-Trained Visual Representations for Model-Based RL*, NeurIPS 2024, arXiv 2411.10175 | Partly: pretrained visual representations (PVRs) vs autoencoders trained on task data; diversity groups are formed post hoc | No | No | No. They find PVRs do not generalize better out of distribution, that "data diversity and network architecture are the most important contributors", and that dynamics prediction error is a weak explanation of performance (Pendulum only). |
| Fang et al., *Efficient Latent Planning with Pretrained Encoders*, arXiv 2612.06637 (Dec 2026) | No (one off-the-shelf frozen encoder) | No (per-environment predictor; color shift only) | No | No. They argue that prediction accuracy does not explain their reversal and blame the goal cost. |
| Srivastava, Sathish, Rao, *Toward Planning Representations That Separate Task Structure from Visual Content*, arXiv 2611.19621 (Nov 2026) | No (training is in one house; appearance changes only at test time) | No | No | No. Frozen DINOv2 features help under appearance shift; the authors say their findings do not extend to unseen layouts. |
| Terver et al., *What Drives Success in Physical Planning with JEPA World Models?*, arXiv 2512.24497 | No (frozen encoders; they study the predictor) | Quantity only (2–100% of the data), not diversity | No | No |
| Sobal et al., PLDM, arXiv 2502.14819 | Joint diversity only | Joint | No | No. Joint diversity helps; no component crossing. |

## Verdict

No paper found makes the claim that a more diverse encoder hurts held-out planning when the dynamics model is trained on narrow data, nor crosses encoder and dynamics data diversity factorially. The general idea that a frozen representation can be mismatched to downstream data has antecedents (Schneider et al.; the joint-versus-separate training discussion in DINO-world, arXiv 2507.19468). A paper on the mismatch must cite these and be precise about what is new: the factorial crossing at fixed total data, and the measured link to held-out rollout error.

This does not trigger the "closest paper already makes our main claim" STOP condition.

## Not yet checked

AdaJEPA (2606.32026) and JEPA-TTT (2610.00722) were seen only as search snippets and must be read in full before submission. The same goes for any 2027 preprint; re-run the search before the abstract deadline.
