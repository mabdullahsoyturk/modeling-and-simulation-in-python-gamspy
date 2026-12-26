"""Newton's law of cooling, and the rate that explains a measurement (chapters/chap15.ipynb).

Difference equation with a step of one minute. In the first solve the rate r is given; in the second it is a
free variable and the final temperature is fixed to 70 degrees.
"""

import gamspy as gp


def cooling(T_init, t_end, r_guess, T_final):
    """Return (final temperature for r_guess, r that leads to T_final)."""
    m = gp.Container()
    t = gp.Set(m, "t", records=range(t_end + 1), description="minutes")
    T_env = gp.Parameter(m, "T_env", records=22, description="temperature of the room")

    r = gp.Variable(m, "r", description="cooling rate per minute")
    T = gp.Variable(m, "temp", domain=t, description="temperature (C)")
    step = gp.Equation(m, "step", domain=t)
    step[t].where[~t.last] = T[t.lead(1)] == T[t] - r * (T[t] - T_env)
    model = gp.Model(m, "cooling", equations=[step], problem="CNS")

    T.fx["0"] = T_init
    r.fx = r_guess
    model.solve(solver="CONOPT")
    assert model.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), model.status
    simulated = T.toDict()[str(t_end)]

    r.lo, r.up = 0, 1
    T.fx[str(t_end)] = T_final
    model.solve(solver="CONOPT")
    assert model.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), model.status
    return simulated, float(r.toValue())


def solve():
    simulated, r_coffee = cooling(T_init=90, t_end=30, r_guess=0.01, T_final=70)
    return {"T_final": simulated, "r_coffee": r_coffee}


if __name__ == "__main__":
    print(solve())
