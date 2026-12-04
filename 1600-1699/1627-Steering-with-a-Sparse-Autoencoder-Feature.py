import numpy as np


def feature_activation(x, W_enc, b_enc, j):
    x = np.asarray(x, dtype=float)
    W_enc = np.asarray(W_enc, dtype=float)
    b_enc = np.asarray(b_enc, dtype=float)
    z = float(x @ W_enc[:, j] + b_enc[j])
    return max(z, 0.0)


def steer_feature(x, W_enc, b_enc, W_dec, j, target):
    x = np.asarray(x, dtype=float)
    W_dec = np.asarray(W_dec, dtype=float)
    z = feature_activation(x, W_enc, b_enc, j)
    return x + (target - z) * W_dec[j]


def steer_batch(X, W_enc, b_enc, W_dec, j, target):
    X = np.asarray(X, dtype=float)
    return np.array([steer_feature(row, W_enc, b_enc, W_dec, j, target) for row in X])


def feature_logit_effect(W_dec, W_U, j, k):
    W_dec = np.asarray(W_dec, dtype=float)
    W_U = np.asarray(W_U, dtype=float)
    effect = W_dec[j] @ W_U

    desc = sorted(range(len(effect)), key=lambda i: (-effect[i], i))
    top = [(int(i), round(float(effect[i]), 4)) for i in desc[:k]]

    asc = sorted(range(len(effect)), key=lambda i: (effect[i], i))
    bottom = [(int(i), round(float(effect[i]), 4)) for i in asc[:k]]

    return (top, bottom)


def steering_delta_logits(x, W_enc, b_enc, W_dec, W_U, j, target):
    x = np.asarray(x, dtype=float)
    W_U = np.asarray(W_U, dtype=float)
    steered = steer_feature(x, W_enc, b_enc, W_dec, j, target)
    return W_U.T @ (steered - x)