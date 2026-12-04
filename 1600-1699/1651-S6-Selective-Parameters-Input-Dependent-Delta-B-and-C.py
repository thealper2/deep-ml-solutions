import numpy as np


def softplus(z):
    """Numerically stable log(1 + exp(z)), elementwise."""
    z = np.asarray(z, dtype=float)
    return np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z)))


def inv_softplus(y):
    """Inverse of softplus for y > 0, elementwise."""
    y = np.asarray(y, dtype=float)
    return y + np.log(-np.expm1(-y))


def s6_projections(x, W_x, W_dt, b_dt):
    """x: (B, L, ED); W_x: (ED, R + 2N); W_dt: (R, ED); b_dt: (ED,).

    Returns (delta (B, L, ED), B (B, L, N), C (B, L, N)).
    """
    x = np.asarray(x, dtype=float)
    W_x = np.asarray(W_x, dtype=float)
    W_dt = np.asarray(W_dt, dtype=float)
    b_dt = np.asarray(b_dt, dtype=float)

    R = W_dt.shape[0]
    N = (W_x.shape[1] - R) // 2

    proj = x @ W_x
    dt = proj[..., :R]
    B = proj[..., R:R + N]
    C = proj[..., R + N:]

    delta = softplus(dt @ W_dt + b_dt)
    return delta, B, C
