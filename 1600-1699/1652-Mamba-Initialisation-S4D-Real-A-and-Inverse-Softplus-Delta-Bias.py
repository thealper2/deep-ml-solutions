import numpy as np


def softplus(x):
    """Numerically stable elementwise log(1 + exp(x))."""
    x = np.asarray(x, dtype=float)
    return np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))


def inv_softplus(y):
    """Numerically stable inverse of softplus for y > 0."""
    y = np.asarray(y, dtype=float)
    return y + np.log(-np.expm1(-y))


def mamba_ssm_init(ED, N, rng, dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4):
    """Return {"A_log", "A", "D", "delta", "dt_bias"} for the Mamba SSM initialisation."""
    row = np.log(np.arange(1, N + 1, dtype=float))
    A_log = np.tile(row, (ED, 1))

    A = -np.exp(A_log)

    D = np.ones(ED, dtype=float)

    u = rng.random(ED)
    log_min = np.log(dt_min)
    log_max = np.log(dt_max)
    delta = np.exp(u * (log_max - log_min) + log_min)
    delta = np.maximum(delta, dt_init_floor)

    dt_bias = inv_softplus(delta)

    return {
        "A_log": A_log,
        "A": A,
        "D": D,
        "delta": delta,
        "dt_bias": dt_bias,
    }