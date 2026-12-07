import numpy as np

def select_pseudo_labels(probs, threshold):
    probs = np.asarray(probs, dtype=float)
    max_probs = probs.max(axis=1)
    labels = probs.argmax(axis=1)

    idx = []
    lbls = []
    for i in range(probs.shape[0]):
        if max_probs[i] >= threshold:
            idx.append(i)
            lbls.append(int(labels[i]))

    return idx, lbls

def sharpen(probs, T):
    probs = np.asarray(probs, dtype=float)
    powered = probs ** (1.0 / T)
    return powered / powered.sum(axis=1, keepdims=True)

def unlabeled_losses(probs, T):
    probs = np.asarray(probs, dtype=float)
    N = probs.shape[0]

    labels = probs.argmax(axis=1)
    self_training = float(-np.mean(np.log(probs[np.arange(N), labels])))

    entropy = float(-np.mean(np.sum(probs * np.log(probs), axis=1)))

    sharp = sharpen(probs, T)
    sharpened_ce = float(-np.mean(np.sum(sharp * np.log(probs), axis=1)))

    return {
        "self_training": self_training,
        "entropy": entropy,
        "sharpened_ce": sharpened_ce,
    }
