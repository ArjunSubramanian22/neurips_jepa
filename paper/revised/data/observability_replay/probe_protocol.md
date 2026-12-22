# Probe protocol

Split: episode 0-1799 train / 1800-1999 val. Frozen representations.
Linear: nn.Linear, AdamW lr=1e-2, wd=1e-4, 80 epochs, seed 0.
MLP:  d->128->C ReLU, same optimizer/epochs/seed. No search.
Raw raster: area-downsample to 16x16, flatten, same probes.
History: concat selected times; mean pool; [z_t, z_t-z_0].
