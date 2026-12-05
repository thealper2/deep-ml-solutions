import numpy as np


def modular_dataset(p, task, train_frac, seed):
    """All pairs (a, b) in [0, p)^2 with labels for task in {"add", "sq", "cube_add"}.

    Returns (inputs (N, 2), labels (N,), train_idx, test_idx) with a seeded permutation split.
    """
    N = p * p
    a = np.repeat(np.arange(p), p)
    b = np.tile(np.arange(p), p)
    inputs = np.stack([a, b], axis=1).astype(int)

    if task == "add":
        labels = (a + b) % p
    elif task == "sq":
        labels = (a * a + b * b) % p
    elif task == "cube_add":
        labels = (a * a * a + b) % p
    else:
        raise ValueError(f"unknown task {task!r}")

    labels = labels.astype(int)

    perm = np.random.default_rng(seed).permutation(N)
    n_train = int(train_frac * N)
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]

    return inputs, labels, train_idx, test_idx