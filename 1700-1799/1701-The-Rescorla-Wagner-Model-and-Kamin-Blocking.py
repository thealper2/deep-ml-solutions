import numpy as np

def rescorla_wagner(trials, n_cs, alpha, w0=None):
    if w0 is None:
        w = np.zeros(n_cs, dtype=float)
    else:
        w = np.array(w0, dtype=float, copy=True)

    alpha = np.asarray(alpha, dtype=float)
    if alpha.ndim == 0:
        alpha = np.full(n_cs, float(alpha))

    deltas = []
    for present, us in trials:
        x = np.zeros(n_cs, dtype=float)
        for i in present:
            x[i] = 1.0

        v_hat = float(w @ x)
        delta = us - v_hat
        deltas.append(delta)

        w = w + alpha * delta * x

    return w, deltas