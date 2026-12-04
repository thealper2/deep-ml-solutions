import numpy as np


def softplus(z):
    """Stable elementwise log(1 + exp(z))."""
    z = np.asarray(z, dtype=float)
    return np.maximum(z, 0) + np.log1p(np.exp(-np.abs(z)))


def sigmoid(z):
    """Stable elementwise 1 / (1 + exp(-z))."""
    z = np.asarray(z, dtype=float)
    return 0.5 * (1 + np.tanh(z / 2))


def selective_ssm_scalar(x, w, b, A=-1.0, B=1.0, C=1.0, h0=0.0):
    """One-state selective SSM with exact ZOH. Return (y, delta) with the shape of x."""
    x = np.asarray(x, dtype=float)
    single = x.ndim == 1
    if single:
        x = x[:, None]

    L, ch = x.shape
    delta = softplus(w * x + b)

    A_bar = np.exp(delta * A)
    B_bar = np.expm1(delta * A) / A * B

    h = np.broadcast_to(np.asarray(h0, dtype=float), (ch,)).copy()
    y = np.zeros((L, ch))
    for t in range(L):
        h = A_bar[t] * h + B_bar[t] * x[t]
        y[t] = C * h

    if single:
        return y[:, 0], delta[:, 0]

    return y, delta


def gated_rnn(x, w, b, h0=0.0):
    """h_t = (1 - g_t) h_{t-1} + g_t x_t with g_t = sigmoid(w x_t + b). Return (h, g)."""
    x = np.asarray(x, dtype=float)
    single = x.ndim == 1
    if single:
        x = x[:, None]

    L, ch = x.shape
    g = sigmoid(w * x + b)

    h_state = np.broadcast_to(np.asarray(h0, dtype=float), (ch,)).copy()
    h_out = np.zeros((L, ch))
    for t in range(L):
        h_state = (1 - g[t]) * h_state + g[t] * x[t]
        h_out[t] = h_state

    if single:
        return h_out[:, 0], g[:, 0]

    return h_out, g


def theorem1_check(x, w, b, h0=0.0):
    """Return {"ssm", "rnn", "gates", "delta", "max_abs_diff"}."""
    y, delta = selective_ssm_scalar(x, w, b, A=-1.0, B=1.0, C=1.0, h0=h0)
    h, g = gated_rnn(x, w, b,  h0=h0)

    diff = float(np.max(np.abs(y - h)))

    return {
        "ssm": y,
        "rnn": h,
        "gates": g,
        "delta": delta,
        "max_abs_diff": diff,
    }