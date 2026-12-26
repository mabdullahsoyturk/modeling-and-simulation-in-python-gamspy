"""HIV concentration during acute infection, model of Phillips (1996) (examples/hiv_model.ipynb).

R, L, E are activated uninfected, latently infected and actively infected cells, V are free virions. Scheme of
fourth order (Hermite-Simpson) with intervals of 0.1 days. The virus first grows by nine orders of magnitude, so
the 120 days are solved in windows of 5 days, each starting from the end of the previous one, and L, E, V are
expressed in units of a size that is updated for every window.
"""

import gamspy as gp

DAYS = 120
WINDOW = 5
INTERVALS = 50  # per window; every interval has a point in the middle


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=range(2 * INTERVALS + 1), description="end points (even) and midpoints (odd)")
    h = WINDOW / INTERVALS
    odd = gp.math.mod(gp.Ord(n) - 1, 2) == 1
    end = (gp.math.mod(gp.Ord(n) - 1, 2) == 0) & (gp.Ord(n) > 1)
    gamma, mu, tau, beta, p = 1.36, 1.36e-3, 0.2, 0.00027, 0.1
    alpha, sigma, delta, pi = 3.6e-2, 2, 0.33, 100
    size = gp.Parameter(m, "size", records=1, description="unit of L, E and V")

    R, L, E, V = (gp.Variable(m, name, domain=n) for name in ("R", "L", "E", "V"))
    slopes = {
        R: lambda i: gamma * tau - mu * R[i] - beta * size * R[i] * V[i],
        L: lambda i: p * beta * R[i] * V[i] - mu * L[i] - alpha * L[i],
        E: lambda i: (1 - p) * beta * R[i] * V[i] + alpha * L[i] - delta * E[i],
        V: lambda i: pi * E[i] - sigma * V[i],
    }
    for x, slope in slopes.items():
        middle = gp.Equation(m, f"middle_{x.name}", domain=n)
        simpson = gp.Equation(m, f"simpson_{x.name}", domain=n)
        a, b = n.lag(1), n.lead(1)
        middle[n].where[odd] = x[n] == (x[a] + x[b]) / 2 + h / 8 * (slope(a) - slope(b))
        simpson[n].where[end] = x[n] == x[n.lag(2)] + h / 6 * (slope(n.lag(2)) + 4 * slope(a) + slope(n))
    infection = gp.Model(m, "infection", equations=m.getEquations(), problem="CNS")

    state = {"R": 200, "L": 0, "E": 0, "V": 4e-7}
    result = {}
    for day in range(WINDOW, DAYS + 1, WINDOW):
        unit = max(state["L"], state["E"], state["V"] / 100)
        size.setRecords(unit)
        for x in slopes:
            value = state[x.name] / (1 if x is R else unit)
            x.l[n] = value
            x.fx["0"] = value
        infection.solve(solver="CONOPT")
        assert infection.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), infection.status
        state = {x.name: float(x.toDense()[-1]) * (1 if x is R else unit) for x in slopes}
        if day in (20, 40, 120):
            result[f"day_{day}"] = state
    return result


if __name__ == "__main__":
    print(solve())
