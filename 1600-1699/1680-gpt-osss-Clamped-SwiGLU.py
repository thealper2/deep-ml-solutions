import numpy as np

def gptoss_swiglu(x, alpha=1.702, limit=7.0):
    x = np.asarray(x, dtype=np.float64)
    g = x[..., 0::2]
    l = x[..., 1::2]

    g = np.minimum(g, limit)
    l = np.minimum(np.maximum(l, -limit), limit)

    sig = 1.0 / (1.0 + np.exp(-alpha * g))
    return g * sig * (l + 1.0)