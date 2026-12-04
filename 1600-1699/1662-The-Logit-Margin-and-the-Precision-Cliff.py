import numpy as np


def logit_margin(z, t):
    """Margin m = z_t - log sum_{j != t} exp(z_j), computed stably; returns a Python float."""
    z = np.asarray(z, dtype=float)
    mask = np.ones(len(z), dtype=bool)
    mask[t] = False
    others = z[mask]
    m_others = np.max(others)
    log_sum = m_others + np.log(np.sum(np.exp(others - m_others)))
    return float(z[t] - log_sum)


def precision_cliff(dtype):
    """Smallest m >= 0 at which 1/(1 + exp(-m)) == 1 when evaluated in dtype; bisection on a float64 m.

    Returns the margin rounded to 4 decimals.
    """
    def saturates(m):
        e = np.array([np.exp(-m)], dtype=np.float64)[0]
        val = dtype(1) + dtype(e)
        recip = dtype(1) / val
        return recip == dtype(1)

    lo, hi = 0.0, 100.0
    while hi - lo > 1e-9:
        mid = (lo + hi) / 2
        if saturates(mid):
            hi = mid
        else:
            lo = mid

    return round((lo + hi) / 2, 4)
