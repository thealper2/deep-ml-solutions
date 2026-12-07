import numpy as np

def online_simple_regression(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    N = len(xs)

    out = np.zeros((N, 2), dtype=float)

    n = 0
    mean_x = 0.0
    mean_y = 0.0
    c_xx = 0.0
    c_xy = 0.0

    for i in range(N):
        x = xs[i]
        y = ys[i]
        n += 1

        dx = x - mean_x
        dy = y - mean_y
        mean_x += dx / n
        mean_y += dy / n

        c_xx += (dx * (x - mean_x) - c_xx) / n
        c_xy += (dx * (y - mean_y) - c_xy) / n

        if c_xx == 0.0:
            w1 = 0.0
            w0 = mean_y
        else:
            w1 = c_xy / c_xx
            w0 = mean_y - w1 * mean_x

        out[i, 0] = w0
        out[i, 1] = w1

    return out