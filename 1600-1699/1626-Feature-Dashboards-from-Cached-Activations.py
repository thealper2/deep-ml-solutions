import numpy as np


def top_activations(Z, j, k):
    Z = np.asarray(Z, dtype=float)
    col = Z[:, j]
    idxs = sorted(range(len(col)), key=lambda i: (-col[i], i))
    return [(int(i), float(col[i])) for i in idxs[:k]]


def activation_frequency(Z, j):
    Z = np.asarray(Z, dtype=float)
    col = Z[:, j]
    if len(col) == 0:
        return 0.0
    return float((col > 0).mean())


def activation_histogram(Z, j, bins):
    Z = np.asarray(Z, dtype=float)
    col = Z[:, j]
    positive = col[col > 0]
    if len(positive) == 0:
        return ([0] * bins, [0.0] * (bins + 1))
    counts, edges = np.histogram(positive, bins=bins, range=(0, float(positive.max())))
    return (counts.tolist(), edges.tolist())


def context_window(tokens, idx, radius):
    start = max(0, idx - radius)
    end = min(len(tokens), idx + radius + 1)
    return list(tokens[start:end])


def dashboard(Z, tokens, j, k, radius, bins):
    freq = activation_frequency(Z, j)
    top = top_activations(Z, j, k)
    hist = activation_histogram(Z, j, bins)

    top_list = []
    for index, value in top:
        top_list.append({
            "index": index,
            "value": value,
            "context": context_window(tokens, index, radius),
        })

    return {
        "frequency": freq,
        "top": top_list,
        "histogram": hist,
    }