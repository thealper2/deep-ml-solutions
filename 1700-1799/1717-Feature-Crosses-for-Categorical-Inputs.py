import numpy as np

def cross_features(X, levels, pairs):
    N = len(X)
    names = ["1"]
    columns = [np.ones(N, dtype=float)]

    for f, lvls in enumerate(levels):
        for v in lvls:
            names.append(f"{f}={v}")
            col = np.array([1.0 if row[f] == v else 0.0 for row in X], dtype=float)
            columns.append(col),
    
    for (i, j) in pairs:
        li = levels[i]
        lj = levels[j]
        for v in lj:
            for u in li:
                names.append(f"{i}={u}&{j}={v}")
                col = np.array([1.0 if row[i] == u and row[j] == v else 0.0 for row in X], dtype=float)
                columns.append(col)

    Phi = np.column_stack(columns) if columns else np.zeros((N, 0), dtype=float)
    return Phi, names