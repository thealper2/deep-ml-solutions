import numpy as np


def induction_score(A, n, decimals=4):
    A = np.asarray(A, dtype=float)
    H = A.shape[0]
    result = []
    for h in range(H):
        vals = [A[h, t, t - n + 1] for t in range(n, 2 * n)]
        result.append(round(float(np.mean(vals)), decimals))
    return result


def duplicate_token_score(A, n, decimals=4):
    A = np.asarray(A, dtype=float)
    H = A.shape[0]
    result = []
    for h in range(H):
        vals = [A[h, t, t - n] for t in range(n, 2 * n)]
        result.append(round(float(np.mean(vals)), decimals))
    return result


def find_induction_heads(A, n, threshold=0.5):
    scores = induction_score(A, n)
    return sorted(h for h in range(len(scores)) if scores[h] >= threshold)


def induction_pattern(n):
    """(2n, 2n) ideal induction attention matrix."""
    T = 2 * n
    P = np.zeros((T, T))
    for t in range(T):
        if t < n:
            P[t, 0] = 1.0
        else:
            P[t, t - n + 1] = 1.0
    return P
