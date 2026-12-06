import math

def multinomial_logpmf(counts, theta):
    N = sum(counts)

    log_coef = math.lgamma(N + 1) - sum(math.lgamma(n + 1) for n in counts)

    log_pow = 0.0
    for n, p in zip(counts, theta):
        if p == 0:
            if n > 0:
                return -math.inf
            
            continue
        if n > 0:
            log_pow += n * math.log(p)

    return log_coef + log_pow