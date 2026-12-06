import numpy as np

def simpson_check(events, cases):
    events = np.asarray(events, dtype=float)
    cases = np.asarray(cases, dtype=float)

    rates = events / cases

    mix = cases / cases.sum(axis=1, keepdims=True)

    total_cases = cases.sum()
    pooled_mix = cases.sum(axis=0) / total_cases

    aggregate = events.sum(axis=1) / cases.sum(axis=1)

    standardized = rates @ pooled_mix

    a = rates[0]
    b = rates[1]
    if np.all(a < b) and aggregate[0] > aggregate[1]:
        reversal = True
    elif np.all(a > b) and aggregate[0] < aggregate[1]:
        reversal = True
    else:
        reversal = False

    return {
        "rates": rates,
        "mix": mix,
        "aggregate": aggregate,
        "standardized": standardized,
        "reversal": bool(reversal),
    }