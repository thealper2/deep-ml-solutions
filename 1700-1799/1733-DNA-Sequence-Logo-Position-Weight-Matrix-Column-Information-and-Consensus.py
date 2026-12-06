import numpy as np

def sequence_logo(seqs):
    N = len(seqs)
    T = len(seqs[0])
    letters = "ACGT"

    pwm = np.zeros((T, 4), dtype=float)

    for t in range(T):
        counts = np.zeros(4, dtype=float)
        for s in seqs:
            counts[letters.index(s[t])] += 1
        pwm[t] = counts / N

    info = np.zeros(T, dtype=float)
    for t in range(T):
        row = pwm[t]
        nz = row > 0
        H = -np.sum(row[nz] * np.log2(row[nz]))
        info[t] = 2.0 - H

    heights = pwm * info[:, None]

    consensus = ""
    for t in range(T):
        best = 0
        for k in range(1, 4):
            if pwm[t, k] > pwm[t, best]:
                best = k
        consensus += letters[best]

    return pwm, info, heights, consensus