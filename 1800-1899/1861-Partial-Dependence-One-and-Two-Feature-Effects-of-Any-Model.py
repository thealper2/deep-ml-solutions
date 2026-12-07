import numpy as np

def _to_log_odds(p):
    p = np.asarray(p, dtype=float)
    return np.log(p / (1 - p))

def partial_dependence(predict_fn, X, k, grid, log_odds=False):
    X = np.asarray(X, dtype=float)
    N = X.shape[0]
    results = []

    for g in grid:
        Xm = X.copy()
        Xm[:, k] = g
        preds = np.asarray(predict_fn(Xm), dtype=float)
        if log_odds:
            preds = _to_log_odds(preds)
        results.append(np.mean(preds))

    return np.array(results, dtype=float)

def partial_dependence_2d(predict_fn, X, j, k, grid_j, grid_k, log_odds=False):
    X = np.asarray(X, dtype=float)
    results = np.zeros((len(grid_j), len(grid_k)), dtype=float)

    for a, gj in enumerate(grid_j):
        for b, gk in enumerate(grid_k):
            Xm = X.copy()
            Xm[:, j] = gj
            Xm[:, k] = gk
            preds = np.asarray(predict_fn(Xm), dtype=float)
            if log_odds:
                preds = _to_log_odds(preds)
            results[a, b] = np.mean(preds)
        
    return results
