import numpy as np


def random_unit_vectors(rng, n, d):
    V = rng.normal(size=(n, d))
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    return V / norms


def max_abs_cosine(V):
    V = np.asarray(V, dtype=float)
    G = np.abs(V @ V.T)
    np.fill_diagonal(G, 0.0)
    return float(G.max())


def greedy_pack(rng, d, eps, max_tries):
    kept = []
    for _ in range(max_tries):
        v = rng.normal(size=d)
        v = v / np.linalg.norm(v)
        ok = True
        for u in kept:
            if abs(float(np.dot(v, u))) > eps:
                ok = False
                break
        if ok:
            kept.append(v)
    if not kept:
        return np.zerod((0, d))
    return np.array(kept)


def interference(V, x):
    V = np.asarray(V, dtype=float)
    x = np.asarray(x, dtype=float)
    h = V.T @ x
    x_hat = V @ h
    return x_hat - x


def relu_readout_error(V, x):
    V = np.asarray(V, dtype=float)
    x = np.asarray(x, dtype=float)
    recon = np.maximum(V @ (V.T @ x), 0)
    diff = recon - x
    return float(np.sum(diff * diff))
