"""Exploratory fixed-H5 density advection comparator; uses both goals jointly."""
import argparse
import numpy as np

def score(frames, suffix, radius=0.1):
    x = np.asarray(frames, dtype=float)
    a = np.asarray(suffix, dtype=float)
    if x.ndim != 5 or x.shape[1:3] != (4, 3) or a.shape != (len(x), 2, 5, 4):
        raise ValueError('invalid cache shapes')
    n, _, _, h, w = x.shape
    if n < 1 or h < 3 or w < 3 or radius <= 0 or not np.isfinite(radius):
        raise ValueError('invalid size or radius')
    if not np.isfinite(x).all() or not np.isfinite(a).all() or (x < 0).any():
        raise ValueError('nonfinite or negative image')
    rho = x[:, 1, 0] / 255.0
    if (rho.sum(axis=(-2, -1)) <= 0).any():
        raise ValueError('empty H5 density')
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing='ij')
    flux_x = np.zeros((n, 2, h, w))
    flux_y = np.zeros_like(flux_x)
    for t in range(5):
        cx = a[:, :, t, 0, None, None]
        cy = a[:, :, t, 1, None, None]
        kernel = np.exp(-((xx - cx)**2 + (yy - cy)**2) / (2 * radius**2))
        mass = kernel * rho[:, None]
        denom = mass.sum(axis=(-2, -1), keepdims=True)
        if (denom < 1e-14).any():
            raise ValueError('contact kernel has no visible mass')
        field = (5 - t) * mass / denom
        flux_x += field * a[:, :, t, 2, None, None]
        flux_y += field * a[:, :, t, 3, None, None]
    pred = -np.gradient(flux_x, 1 / (w - 1), axis=-1) - np.gradient(flux_y, 1 / (h - 1), axis=-2)
    contrast = pred[:, 0] - pred[:, 1]
    goals = (x[:, 2, 0] - x[:, 3, 0]) / 255.0
    dot = (contrast * goals).sum(axis=(-2, -1))
    norm = np.sqrt((contrast**2).sum(axis=(-2, -1)) * (goals**2).sum(axis=(-2, -1)))
    return np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 1e-14)

def credit(s, tol=1e-8):
    s = np.asarray(s, dtype=float)
    if not np.isfinite(s).all() or tol < 0:
        raise ValueError('invalid score or tolerance')
    return np.where(s > tol, 1.0, np.where(s < -tol, 0.0, 0.5))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache')
    p.add_argument('--radius', type=float, default=0.1)
    args = p.parse_args()
    with np.load(args.cache, allow_pickle=False) as d:
        s = score(d['frames'], d['suffix'], args.radius)
    c = credit(s)
    print(args.cache, 'n', len(s), 'credit', c.mean(), 'ties', int((c == 0.5).sum()), 'score range', float(s.min()), float(s.max()))
