import numpy as np


def pattern_stats(A, decimals=4):
    """{"prev_token", "self", "first_token", "entropy"}: one rounded value per head."""
    A = np.asarray(A, dtype=float)
    H, T, _ = A.shape

    prev_token = []
    self_score = []
    first_token = []
    entropy = []

    for h in range(H):
        if T >= 2:
            prev_vals = [A[h, t, t - 1] for t in range(1, T)]
            prev_token.append(round(float(np.mean(prev_vals)), decimals))
            first_vals = [A[h, t, 0] for t in range(1, T)]
            first_token.append(round(float(np.mean(first_vals)), decimals))
        else:
            prev_token.append(0.0)
            first_token.append(0.0)

        diag = [A[h, t, t] for t in range(T)]
        self_score.append(round(float(np.mean(diag)), decimals))

        ents = []
        for t in range(T):
            row = A[h, t]
            e = -np.sum(np.where(row > 0, row * np.log(row), 0.0))
            ents.append(e)
        entropy.append(round(float(np.mean(ents)), decimals))

    return {
        "prev_token": prev_token,
        "self": self_score,
        "first_token": first_token,
        "entropy": entropy,
    }


def repeated_sequence(rng, n, vocab):
    """n random token ids followed by the same n again (list of length 2n)."""
    seq = rng.integers(0, vocab, n)
    return [int(x) for x in seq] + [int(x) for x in seq]


def label_heads(stats, prev_thresh=0.5, self_thresh=0.5, first_thresh=0.5):
    labels = []
    H = len(stats["prev_token"])
    for h in range(H):
        if stats["prev_token"][h] >= prev_thresh:
            labels.append("previous")
        elif stats["self"][h] >= self_thresh:
            labels.append("self")
        elif stats["first_token"][h] >= first_thresh:
            labels.append("sink")
        else:
            labels.append("other")
    return labels