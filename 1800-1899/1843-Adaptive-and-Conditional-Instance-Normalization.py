import numpy as np

def _instance_stats(phi, eps):
    mean = phi.mean(axis=(2, 3), keepdims=True)
    var = phi.var(axis=(2, 3), keepdims=True)
    std = np.sqrt(var + eps)
    return mean, std

def cin(phi_c, gamma_s, beta_s, eps=1e-5):
    phi_c = np.asarray(phi_c, dtype=float)
    gamma_s = np.asarray(gamma_s, dtype=float).reshape(1, -1, 1, 1)
    beta_s = np.asarray(beta_s, dtype=float).reshape(1, -1, 1, 1)

    mean, std = _instance_stats(phi_c, eps)
    return gamma_s * (phi_c - mean) / std + beta_s

def adain(phi_c, phi_s, eps=1e-5):
    phi_c = np.asarray(phi_c, dtype=float)
    phi_s = np.asarray(phi_s, dtype=float)

    mean_c, std_c = _instance_stats(phi_c, eps)
    mean_s, std_s = _instance_stats(phi_s, eps)

    return std_s * (phi_c - mean_c) / std_c + mean_s
