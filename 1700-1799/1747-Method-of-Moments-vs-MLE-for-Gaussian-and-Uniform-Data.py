import numpy as np

def mom_gaussian(y):
    y = np.asarray(y, dtype=float)
    mu = float(np.mean(y))
    var = float(np.mean(y ** 2) - mu ** 2)
    return (mu, var)

def mle_gaussian(y):
    y = np.asarray(y, dtype=float)
    mu = float(np.mean(y))
    var = float(np.mean((y - mu) ** 2))
    return (mu, var)

def mom_uniform(y):
    y = np.asarray(y, dtype=float)
    m1 = float(np.mean(y))
    m2 = float(np.mean(y ** 2))
    var = m2 - m1 ** 2
    half_width = float(np.sqrt(3.0 * var))
    theta1 = m1 - half_width
    theta2 = m1 + half_width
    return (theta1, theta2)

def mle_uniform(y):
    y = np.asarray(y, dtype=float)
    return (float(np.min(y)), float(np.max(y)))

def uniform_loglik(theta1, theta2, y):
    y = np.asarray(y, dtype=float)
    if theta2 <= theta1:
        return float("-inf")
    if np.any(y < theta1) or np.any(y > theta2):
        return float("-inf")
    return float(-len(y) * np.log(theta2 - theta1))
