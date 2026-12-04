import numpy as np


def discretize(delta, A, B_in, method="zoh"):
    """Return (A_bar, B_bar), each of shape (B, L, ED, N).

    delta: (B, L, ED), A: (ED, N), B_in: (B, L, N); method is "zoh" or "euler".
    """
    delta = np.asarray(delta, dtype=float)
    A = np.asarray(A, dtype=float)
    B_in = np.asarray(B_in, dtype=float)

    d = delta[:, :, :, None]
    a = A[None, None, :, :]

    A_bar = np.exp(d * a)

    if method == "zoh":
        x = d * a
        num = np.expm1(x)
        denom = np.where(A[None, None, :, :] == 0, 1.0, A[None, None, :, :])
        ratio = num / denom
        ratio = np.where(A[None, None, :, :] == 0, d, ratio)
        B_bar = ratio * B_in[:, :, None, :]
    elif method == "euler":
        B_bar = d * B_in[:, :, None, :]
    else:
        raise ValueError(f"unknown method {method!r}")

    return A_bar, B_bar