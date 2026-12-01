import numpy as np


def access_counts(topk_indices, n_slots):
    flat = np.asarray(topk_indices).reshape(-1)
    return np.bincount(flat, minlength=n_slots).astype(int)


def slot_tfidf(tf, df, n_background):
    tf = np.asarray(tf, dtype=float)
    df = np.asarray(df, dtype=float)
    return tf * np.log(n_background / (df + 1))


def sparse_update_mask(scores, t):
    scores = np.asarray(scores, dtype=float)
    N = scores.shape[0]
    mask = np.zeros(N, dtype=bool)

    if t <= 0:
        return mask

    positive = scores > 0
    if not positive.any():
        return mask

    order = np.argsort(-scores, kind="stable")
    count = 0
    for idx in order:
        if count >= t:
            break
        if scores[idx] <= 0:
            break
        mask[idx] = True
        count += 1
    
    return mask


def apply_sparse_update(values, grads, mask, lr):
    values = np.asarray(values, dtype=float)
    grads = np.asarray(grads, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    out = values.copy()
    out[mask] = out[mask] - lr * grads[mask]
    return out


def interference_rate(background_topk, mask):
    background_topk = np.asarray(background_topk)
    mask = np.asarray(mask, dtype=bool)

    if background_topk.shape[0] == 0:
        return 0.0

    hit = np.array([mask[row].any() for row in background_topk])
    return float(hit.mean())
