import numpy as np


def soft_target_grad_standard(z_S, z_T, dtype):
    """Autodiff-style gradient of the soft-target cross-entropy, every step in dtype.

    p by the forward softmax; q by exponentiating the student's log-softmax; g = q * sum(p) - p.
    Returns an array of dtype.
    """
    z_S = np.asarray(z_S, dtype=dtype)
    z_T = np.asarray(z_T, dtype=dtype)

    zt = z_T - np.max(z_T)
    et = np.exp(zt)
    p = (et / np.sum(et)).astype(dtype)

    zs = z_S - np.max(z_S)
    es = np.exp(zs)
    sum_es = np.sum(es)
    log_sum = np.log(sum_es)
    ell = (zs - log_sum).astype(dtype)

    g = (np.exp(ell) * np.sum(p) - p).astype(dtype)
    return g


def residual_at_equality(z_T, dtype):
    """L2 norm (Python float) of the standard gradient at z_S = z_T."""
    g = soft_target_grad_standard(z_T, z_T, dtype)
    g64 = g.astype(np.float64)
    return float(np.sqrt(np.sum(g64 * g64)))
