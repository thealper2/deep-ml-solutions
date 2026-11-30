import numpy as np


def dormant_ratio(H, tau):
    """(fraction of dormant units, sorted dormant indices) using scores relative to the layer mean."""
    H = np.asarray(H, dtype=float)
    N, U = H.shape

    means = np.abs(H).mean(axis=0)
    overall = means.mean()

    if overall == 0:
        scores = np.zeros(U)
    else:
        scores = means / overall

    dormant = sorted(int(u) for u in range(U) if scores[u] <= tau)
    ratio = len(dormant) / U
    return ratio, dormant


def effective_rank(H, eps=1e-12):
    """exp(entropy of normalised singular values) of the column-centred activations."""
    H = np.asarray(H, dtype=float)
    Hc = H - H.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Hc, compute_uv=False)

    sv = sv[sv >= eps]
    if sv.size == 0:
        return 0.0

    p = sv / sv.sum()
    entropy = -np.sum(p * np.log(p))
    return float(np.exp(entropy))


def plasticity_report(H, W, tau, decimals=4):
    ratio, _ = dormant_ratio(H, tau)
    er = effective_rank(H)
    W = np.asarray(W, dtype=float)
    norm = float(np.sqrt(np.sum(W * W)))

    return {
        "dormant_ratio": round(ratio, decimals),
        "effective_rank": round(er, decimals),
        "weight_norm": round(norm, decimals),
    }