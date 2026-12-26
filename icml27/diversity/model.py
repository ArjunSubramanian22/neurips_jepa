"""M1: small LeWM-style world model for 64-pixel observations.

Objective: next-latent prediction plus SIGReg (weight 0.09), history 3,
one prediction step, action blocks of five environment actions, 192-d
latent, BatchNorm projector heads, AdaLN-conditioned causal predictor, all as
in the released LeWM recipe, with smaller encoders and predictor.
"""

import torch
from torch import nn

from icml27.diversity.lewm_module import MLP, SIGReg, ARPredictor, Embedder, Transformer

LATENT = 192
HISTORY = 3
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ConvEncoder(nn.Module):
    def __init__(self, width=32, out=LATENT, size=64):
        super().__init__()
        layers, c = [], 3
        for k in range(4):
            layers += [nn.Conv2d(c, width * 2**k, 4, 2, 1), nn.GroupNorm(8, width * 2**k), nn.GELU()]
            c = width * 2**k
        self.net = nn.Sequential(*layers, nn.Flatten())
        self.head = nn.Linear(c * (size // 16) ** 2, out)

    def forward(self, x):
        return self.head(self.net(x))


class ViTEncoder(nn.Module):
    def __init__(self, size=64, patch=8, dim=LATENT, depth=6, heads=3, mlp=768):
        super().__init__()
        n = (size // patch) ** 2
        self.patch = nn.Conv2d(3, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02)
        self.body = Transformer(dim, dim, dim, depth, heads, dim // heads, mlp, 0.0)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        # Bidirectional attention: Transformer blocks default to causal, so
        # pass through the blocks with causal disabled.
        x = self.body.input_proj(x)
        for block in self.body.layers:
            x = x + block.attn(block.norm1(x), causal=False)
            x = x + block.mlp(block.norm2(x))
        return self.body.output_proj(self.body.norm(x))[:, 0]


class WorldModel(nn.Module):
    def __init__(self, encoder="conv", size=64, action_dim=10, depth=4, heads=4, dim_head=48, mlp=768, norm="batch"):
        """norm (SADL check 2; default "batch" = unchanged): the normalisation inside projector and pred_proj,
        "batch" BatchNorm1d or "layer" LayerNorm (the official module.MLP default)."""
        super().__init__()
        norm_fn = {"batch": nn.BatchNorm1d, "layer": nn.LayerNorm}[norm]
        self.encoder = ConvEncoder(size=size) if encoder == "conv" else ViTEncoder(size=size)
        self.projector = MLP(LATENT, 512, LATENT, norm_fn=norm_fn)
        self.action_encoder = Embedder(input_dim=action_dim, smoothed_dim=action_dim, emb_dim=LATENT)
        self.predictor = ARPredictor(
            num_frames=HISTORY, depth=depth, heads=heads, mlp_dim=mlp, input_dim=LATENT,
            hidden_dim=LATENT, output_dim=LATENT, dim_head=dim_head, dropout=0.1,
        )
        self.pred_proj = MLP(LATENT, 512, LATENT, norm_fn=norm_fn)
        self.sigreg = SIGReg(knots=17, num_proj=1024)

    @staticmethod
    def pixels(images):
        """uint8 (..., H, W, 3) -> normalized float (N, 3, H, W)."""
        x = images.float().div(255).flatten(0, -4).permute(0, 3, 1, 2)
        return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)

    def encode(self, images):
        """images: uint8 (B, T, H, W, 3) -> (B, T, D)."""
        b, t = images.shape[:2]
        z = self.projector(self.encoder(self.pixels(images)))
        return z.view(b, t, -1)

    def predict(self, z, a):
        """z: (B, T, D) history, a: (B, T, D) action embeddings -> (B, T, D)."""
        p = self.predictor(z, a)
        return self.pred_proj(p.flatten(0, 1)).view_as(p)

    def loss(self, images, actions, weight=0.09, return_z=False, reg_mode="batch", groups=None):
        """reg_mode (item F; default "batch" = LeWM, unchanged):
        "tc"    temporally centred SIGReg (TC-LeWM, Liu et al. arXiv 2607.26924, Eq. 2/5): SIGReg on r_t = z_t - mean of
                the window, window = the 4-frame training sequence (their default W = 4); replaces the batch-axis target.
        "group" per-layout SIGReg (after jackshuxu/wm-vit-sigreg, per-environment SIGReg): SIGReg within each group of
                `groups` (B,) with more than one sample, weighted by the group's share of the batch; replaces the
                batch-wide term.
        "vicreg" item 5: VICReg's variance and covariance terms (Bardes et al. 2022) in place of SIGReg, on the same
                tensor (per frame, over the batch); see vicreg()."""
        z = self.encode(images)
        act = self.action_encoder(actions)
        pred = self.predict(z[:, :HISTORY], act[:, :HISTORY])
        pred_loss = (pred - z[:, 1:]).square().mean()
        if reg_mode == "batch":
            reg = self.sigreg(z.transpose(0, 1))
        elif reg_mode == "tc":
            reg = self.sigreg((z - z.mean(1, keepdim=True)).transpose(0, 1))
        elif reg_mode == "group":
            reg = group_sigreg(self.sigreg, z, groups)
        elif reg_mode == "vicreg":
            reg = vicreg(z)
        else:
            raise ValueError(reg_mode)
        if return_z:
            return pred_loss + weight * reg, pred_loss.detach(), reg.detach(), z
        return pred_loss + weight * reg, pred_loss.detach(), reg.detach()

    @torch.no_grad()
    def rollout(self, z0, actions, past_z=None, past_a=None):
        """z0: (B, D) current latent; actions: (B, H, A) blocks -> (B, H, D).

        Optional observed context: past_z (B, P, D) latents of the P previous
        block-spaced frames and past_a (B, P, A) the action blocks executed
        after each of them. Uses a truncated three-step history at every step.
        """
        emb = self.action_encoder(actions)
        hist = z0[:, None]
        if past_z is not None and past_z.shape[1]:
            hist = torch.cat([past_z, hist], 1)
            emb = torch.cat([self.action_encoder(past_a), emb], 1)
        p = hist.shape[1] - 1
        out = []
        for t in range(actions.shape[1]):
            k = p + t
            x = self.predict(hist[:, -HISTORY:], emb[:, max(0, k - HISTORY + 1) : k + 1])[:, -1:]
            hist = torch.cat([hist, x], 1)
            out.append(x)
        return torch.cat(out, 1)


def parameters(module):
    return sum(p.numel() for p in module.parameters())


VICREG_COV = 1 / 25  # VICReg's default coefficients 25 (variance) : 1 (covariance), normalised to variance 1


def vicreg(z, eps=1e-4):
    """Item 5. z (B, T, D). For each frame t, over the batch: variance hinge mean_d relu(1 - sqrt(var_d + eps)) plus
    VICREG_COV * sum of squared off-diagonal covariances / D (Bardes et al. 2022, Eqs. 1-4); mean over frames.
    The invariance term is the prediction loss, as SIGReg's is in LeWM."""
    x = z.transpose(0, 1)  # (T, B, D)
    x = x - x.mean(1, keepdim=True)
    var = torch.relu(1 - torch.sqrt(x.var(1) + eps)).mean(-1)  # (T,)
    cov = x.transpose(1, 2) @ x / (x.shape[1] - 1)  # (T, D, D)
    off = cov.square().sum((1, 2)) - torch.diagonal(cov, dim1=1, dim2=2).square().sum(-1)
    return (var + VICREG_COV * off / x.shape[-1]).mean()


def group_sigreg(sigreg, z, groups):
    """sum over groups g with n_g > 1 of (n_g / B) * SIGReg(z[g]) with z (B, T, D) -> SIGReg input (T, n_g, D)."""
    groups = torch.as_tensor(groups, device=z.device)
    vals, counts = torch.unique(groups, return_counts=True)
    total = z.new_zeros(())
    for v, n in zip(vals.tolist(), counts.tolist()):
        if n > 1:
            total = total + sigreg(z[groups == v].transpose(0, 1)) * (n / z.shape[0])
    return total

