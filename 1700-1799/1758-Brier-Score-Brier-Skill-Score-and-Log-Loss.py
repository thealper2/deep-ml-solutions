import numpy as np

def brier_multiclass(probs, y):
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y, dtype=int)
    N, C = probs.shape
    onehot = np.zeros((N, C), dtype=float)
    onehot[np.arange(N), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))

def brier_binary(p, y):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.mean((p - y) ** 2))

def brier_skill_score(p, y, p_ref=None):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    bs = brier_binary(p, y)
    if p_ref is None:
        p_ref = np.full_like(y, np.mean(y))
    else:
        p_ref = np.asarray(p_ref, dtype=float)
    bs_ref = brier_binary(p_ref, y)
    if bs_ref == 0:
        return 0.0
    return float(1.0 - bs / bs_ref)

def log_loss(probs, y, eps=1e-15):
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y, dtype=int)
    probs = np.clip(probs, eps, 1.0)
    N = probs.shape[0]
    return float(-np.mean(np.log(probs[np.arange(N), y])))

def expected_binary_score(p, q, rule):
    if rule == "log":
        return float(-p * np.log(q) - (1 - p) * np.log(1 - q))
    elif rule == "brier":
        return float(p * (1 - q) ** 2 + (1 - p) * q ** 2)
    elif rule == "zero_one":
        if q > 0.5:
            return float(1 - p)
        elif q < 0.5:
            return float(p)
        else:
            return 0.5
    else:
        raise ValueError(f"unknown rule {rule!r}")