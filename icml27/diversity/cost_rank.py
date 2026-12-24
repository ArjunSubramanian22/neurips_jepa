"""E1 cost ranking check: Spearman rho of a cost against true geodesic distance, by stratum (docs/ICML_DIVERSITY_E1_FIX.md)."""
import numpy as np, torch
from scipy.stats import spearmanr
from icml27.diversity import e1, envs, cost
from icml27.diversity.train import RUNS
from icml27.diversity.model import WorldModel
dev = "mps"
m = WorldModel("conv", size=64, action_dim=10).to(dev)
m.load_state_dict(torch.load(RUNS/"e1_home_conv_s0/final.pt", map_location=dev, weights_only=False)["model"]); m.eval()
head = cost.load_temporal("e1_home_temporal", dev)
E = envs.get("e1"); u = E.NOMINAL
rng = np.random.default_rng(777)
pairs = E.goals(u, 600, rng)
S = np.array([p[0] for p in pairs]); G = np.array([p[1] for p in pairs]); D = np.array([p[2] for p in pairs]); K = np.array([p[3] for p in pairs])
with torch.no_grad():
    zs = m.encode(torch.from_numpy(E.render_many([u]*len(S), S))[:, None].to(dev))[:, 0]
    zg = m.encode(torch.from_numpy(E.render_many([u]*len(G), G))[:, None].to(dev))[:, 0]
    h = head(zs, zg).cpu().numpy(); l2 = (zs - zg).square().sum(-1).cpu().numpy()
eu = np.linalg.norm(S - G, axis=1)
print("all: rho(head, geo)", round(spearmanr(h, D)[0], 3), "rho(l2, geo)", round(spearmanr(l2, D)[0], 3), "rho(euclid, geo)", round(spearmanr(eu, D)[0], 3))
for k in range(3):
    i = K == k
    print("stratum", k, "rho(head,geo)", round(spearmanr(h[i], D[i])[0], 3), "rho(euclid,geo)", round(spearmanr(eu[i], D[i])[0], 3), "head mean", round(float(np.expm1(h[i]).mean()), 1), "geo mean px", round(float(D[i].mean()), 1))
# within long stratum: does head prefer the wall-side (euclid-close but geodesically far) states? detour ratio
i = K == 2
print("long: rho(head, euclid)", round(spearmanr(h[i], eu[i])[0], 3), "rho(head, geo)", round(spearmanr(h[i], D[i])[0], 3))
