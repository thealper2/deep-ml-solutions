import numpy as np


def cl_metrics(R, baseline, decimals=4):
    """ACC, BWT, FWT and forgetting from a (T, T) accuracy matrix (rows = after training task i)."""
    R = np.asarray(R, dtype=float)
    T = R.shape[0]

    ACC = float(np.mean(R[T - 1, :]))

    if T == 1:
        return {
            "ACC": round(ACC, decimals),
            "BWT": 0.0,
            "FWT": 0.0,
            "forgetting": 0.0,
        }

    b = np.broadcast_to(np.asarray(baseline, dtype=float), (T,))

    BWT = float(np.mean([R[T - 1, j] - R[j, j] for j in range(T - 1)]))
    FWT = float(np.mean([R[j - 1, j] - b[j] for j in range(1, T)]))
    F = float(np.mean([
        max(R[l, j] for l in range(T - 1)) - R[T - 1, j]
        for j in range(T - 1)
    ]))

    return {
        "ACC": round(ACC, decimals),
        "BWT": round(BWT, decimals),
        "FWT": round(FWT, decimals),
        "forgetting": round(F, decimals),
    }


def per_task_forgetting(R, decimals=4):
    """List of length T-1: best earlier accuracy minus final accuracy, per task."""
    R = np.asarray(R, dtype=float)
    T = R.shape[0]
    result = []
    for j in range(T - 1):
        mx = max(R[l, j] for l in range(T - 1))
        result.append(round(float(mx - R[T - 1, j]), decimals))
    return result
