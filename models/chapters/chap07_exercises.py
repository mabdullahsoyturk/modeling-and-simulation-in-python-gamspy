"""Quadratic growth written with r and K, for 25 initial populations, exercises 1 and 2 (chapters/chap07.ipynb).

r and K are variables that are linked to alpha and beta. Initial populations above the carrying capacity
shrink towards it. All 25 simulations are one indexed equation system.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=[str(year) for year in range(1950, 2017)], description="years")
    s = gp.Set(m, "s", records=[f"start{p}" for p in range(1, 26)], description="initial populations 1..25 billion")
    alpha = gp.Parameter(m, "alpha", records=0.025)
    beta = gp.Parameter(m, "beta", records=-0.0018)

    r = gp.Variable(m, "r", description="growth rate")
    K = gp.Variable(m, "K", description="carrying capacity (billions)")
    p = gp.Variable(m, "p", domain=[s, t], description="population (billions)")
    define_r = gp.Equation(m, "define_r", definition=r == alpha)
    define_K = gp.Equation(m, "define_K", definition=K * beta == -alpha)
    step = gp.Equation(m, "step", domain=[s, t])
    step[s, t].where[~t.last] = p[s, t.lead(1)] == p[s, t] + r * p[s, t] * (1 - p[s, t] / K)
    p.fx[s, "1950"] = gp.Ord(s)
    p.l[s, t] = gp.Ord(s)
    r.l = 0.02
    K.lo = 1
    K.l = 10

    population = gp.Model(m, "population", equations=[define_r, define_K, step], problem="CNS")
    population.solve(solver="CONOPT")
    assert population.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), population.status
    p = p.toDict()
    return {
        "r": float(r.toValue()),
        "K": float(K.toValue()),
        "p_2016": [p[f"start{n}", "2016"] for n in range(1, 26)],
    }


if __name__ == "__main__":
    print(solve())
