import numpy as np

def class_sampling_probs(counts, q):
    counts = np.asarray(counts, dtype=float)
    weights = counts ** q
    return weights / weights.sum()

def prior_bias(counts):
    counts = np.asarray(counts, dtype=float)
    N = counts.sum()
    return np.log(counts / N)

def logit_adjust(logits, class_prior, tau=1.0):
    logits = np.asarray(logits, dtype=float)
    class_prior = np.asarray(class_prior, dtype=float)
    return logits - tau * np.log(class_prior)[None, :]

def balanced_accuracy(y_true, y_pred, C):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    recalls = []
    for c in range(C):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        recalls.append(float(np.mean(y_pred[mask] == c)))

    return float(np.mean(recalls))
