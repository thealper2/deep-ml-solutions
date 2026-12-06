import numpy as np

def entropy_table(P, base=2):
    P = np.asarray(P, dtype=float)
    P = P / P.sum()

    px = P.sum(axis=1)
    py = P.sum(axis=0)

    def H(p):
        p = p[p > 0]
        return float(-np.sum(p * np.log(p) / np.log(base)))

    H_X = H(px)
    H_Y = H(py)
    H_XY = H(P.ravel())

    H_X_given_Y = H_XY - H_Y
    H_Y_given_X = H_XY - H_X

    nz = P > 0
    pxg = px[:, None]
    pyg = py[None, :]
    I = float(np.sum(P[nz] * np.log(P[nz] / (pxg * pyg)[nz]) / np.log(base)))

    minH = min(H_X, H_Y)
    NMI = I / minH if minH > 0 else 0.0

    def clean(v):
        return 0.0 if abs(v) < 1e-12 else float(v)

    return {
        "H_X": clean(H_X),
        "H_Y": clean(H_Y),
        "H_XY": clean(H_XY),
        "H_X_given_Y": clean(H_X_given_Y),
        "H_Y_given_X": clean(H_Y_given_X),
        "I_XY": clean(I),
        "NMI": clean(NMI),
    }