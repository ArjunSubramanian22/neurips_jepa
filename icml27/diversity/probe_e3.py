"""E3 orientation and position probes (ridge-free kNN and MLP); usage: probe_e3.py RUN DATASET."""
import numpy as np, torch, sys
from icml27.diversity import data
from icml27.diversity.cost import load_world_model
from icml27.diversity.swap import state_features
from icml27.diversity.train import split_episodes
run, dataset = sys.argv[1], sys.argv[2]
dev = "mps"
m, _ = load_world_model(run, dev)
ds = data.Episodes(dataset)
tr, va = split_episodes(ds.meta["episodes"], 0)
rng = np.random.default_rng(0)
def coll(eps):
    Z, Y = [], []
    with torch.no_grad():
        for e in eps:
            Z.append(m.encode(torch.from_numpy(np.array(ds.pixels[e]))[None].to(dev))[0].cpu().numpy())
            Y.append(state_features("e3", ds.states[e]))
    return np.concatenate(Z), np.concatenate(Y)
z, y = coll(np.sort(rng.choice(tr, 400, replace=False))); zv, yv = coll(va[:40])
th = np.asarray(ds.states[:400, :, 4]); print("theta range per episode (deg): median", round(float(np.degrees(np.median(th.max(1)-th.min(1)))),1), "overall std deg", round(float(np.degrees(np.std(th % (2*np.pi)))),1))
def r2(p, t): return 1 - ((p - t)**2).sum(0) / ((t - t.mean(0))**2).sum(0)
# kNN
zt = torch.tensor(z, device=dev); zq = torch.tensor(zv, device=dev)
d = torch.cdist(zq, zt); idx = d.topk(10, largest=False).indices.cpu().numpy()
print("kNN R2 (bx, by, cos, sin):", np.round(r2(y[idx].mean(1), yv), 3))
# MLP probe
X = torch.tensor(z); Y = torch.tensor(y, dtype=torch.float32); mlp = torch.nn.Sequential(torch.nn.Linear(192,512), torch.nn.ReLU(), torch.nn.Linear(512,512), torch.nn.ReLU(), torch.nn.Linear(512,4))
opt = torch.optim.Adam(mlp.parameters(), 1e-3); mu, sd = X.mean(0), X.std(0)+1e-3
for i in range(3000):
    b = torch.randint(len(X), (1024,)); l = (mlp((X[b]-mu)/sd) - Y[b]).square().mean(); opt.zero_grad(); l.backward(); opt.step()
with torch.no_grad(): p = mlp((torch.tensor(zv)-mu)/sd).numpy()
print("MLP R2 (bx, by, cos, sin):", np.round(r2(p, yv), 3))
