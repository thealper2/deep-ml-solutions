import numpy as np

def expected_losses(posterior, loss):
    posterior = np.asarray(posterior, dtype=float)
    loss = np.asarray(loss, dtype=float)
    return posterior @ loss

def bayes_policy(posterior, loss):
    rho = expected_losses(posterior, loss)
    return np.argmin(rho, axis=1).astype(int)

def covid_table(prevalence, sens, spec, drug_cost, qaly_young=60.0, qaly_old=10.0):
    def p_covid_given(test):
        if test == 1:
            num = sens * prevalence
            den = sens * prevalence + (1 - spec) * (1 - prevalence)
        else:
            num = (1 - sens) * prevalence
            den = (1 - sens) * prevalence + spec * (1 - prevalence)
        return num / den

    rows = []
    for test in (0, 1):
        p = p_covid_given(test)
        for age in (0, 1):
            qaly = qaly_young if age == 0 else qaly_old
            cost_nothing = qaly * p
            cost_drugs = drug_cost
            action = 0 if cost_nothing <= cost_drugs else 1
            rows.append([int(test), int(age), float(p), float(cost_nothing), float(cost_drugs), int(action)])

    return rows 
