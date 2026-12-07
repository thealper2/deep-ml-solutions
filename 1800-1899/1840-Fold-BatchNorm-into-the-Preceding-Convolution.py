import numpy as np

def fold_bn(W, b, gamma, beta, running_mean, running_var, eps=1e-5):
    W = np.asarray(W, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    beta = np.asarray(beta, dtype=float)
    running_mean = np.asarray(running_mean, dtype=float)
    running_var = np.asarray(running_var, dtype=float)

    scale = gamma / np.sqrt(running_var + eps)

    W_fold = W * scale[:, None, None, None]

    if b is None:
        b = np.zeros(W.shape[0], dtype=float)
    else:
        b = np.asarray(b, dtype=float)

    b_fold = scale * (b - running_mean) + beta
    
    return W_fold, b_fold