"""Bungee jump that includes the mass of the cord (examples/bungee2.ipynb).

Until the cord is taut, the falling cord accelerates the jumper; afterwards it acts as a spring. The two phases
have free lengths, the second one ends at the lowest point. Both cord masses of the notebook (75 kg and 1 kg) are
solved together. Trapezoidal rule, 200 steps per phase.

The formula for the acceleration by the cord, v^2 / 2 / (2 L / mu + L + y), expects y relative to the attachment
point, but the notebook passes the height above ground. This is kept, so that the results match the notebook.
"""

import gamspy as gp

N = 200


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=range(N + 1), description="time grid of a phase")
    c = gp.Set(m, "c", records=["cord_75", "cord_1"], description="cases")
    cord = gp.Parameter(m, "cord", domain=c, records=[("cord_75", 75), ("cord_1", 1)], description="cord mass (kg)")
    y_attach, L, k, mass, g = 80, 25, 40, 75, 9.8
    drag = g / 60**2  # drag deceleration per v^2, from the terminal velocity of 60 m/s

    h1 = gp.Variable(m, "h1", type="positive", domain=c, description="step of phase 1 (s)")
    h2 = gp.Variable(m, "h2", type="positive", domain=c, description="step of phase 2 (s)")
    y1, v1, y2, v2 = (gp.Variable(m, name, domain=[c, n]) for name in ("y1", "v1", "y2", "v2"))

    def fall(i):
        pull = gp.math.sqr(v1[c, i]) / 2 / (2 * L * mass / cord[c] + L + y1[c, i])
        return -g - pull + drag * gp.math.sqr(v1[c, i])

    def stretch(i):
        return -g + drag * gp.math.sqr(v2[c, i]) + k * (y_attach - L - y2[c, i]) / mass

    after = n.lead(1)
    step_y1, step_v1, step_y2, step_v2 = (
        gp.Equation(m, f"step_{name}", domain=[c, n]) for name in ("y1", "v1", "y2", "v2")
    )
    step_y1[c, n].where[~n.last] = y1[c, after] == y1[c, n] + h1[c] / 2 * (v1[c, n] + v1[c, after])
    step_v1[c, n].where[~n.last] = v1[c, after] == v1[c, n] + h1[c] / 2 * (fall(n) + fall(after))
    step_y2[c, n].where[~n.last] = y2[c, after] == y2[c, n] + h2[c] / 2 * (v2[c, n] + v2[c, after])
    step_v2[c, n].where[~n.last] = v2[c, after] == v2[c, n] + h2[c] / 2 * (stretch(n) + stretch(after))
    link = gp.Equation(m, "link", domain=c)
    link[c] = v2[c, "0"] == v1[c, str(N)]
    y1.fx[c, "0"] = y_attach
    v1.fx[c, "0"] = 0
    y1.fx[c, str(N)] = y_attach - L
    y2.fx[c, "0"] = y_attach - L
    v2.fx[c, str(N)] = 0

    s = (gp.Ord(n) - 1) / N
    h1.l[c] = h2.l[c] = 2.5 / N
    y1.l[c, n].where[~n.first & ~n.last] = y_attach - L * s
    v1.l[c, n].where[~n.first] = -20 * s
    y2.l[c, n].where[~n.first] = (y_attach - L) * (1 - s)
    v2.l[c, n].where[~n.last] = -20 * (1 - s)

    bungee = gp.Model(m, "bungee", equations=m.getEquations(), problem="CNS")
    bungee.solve(solver="CONOPT")
    assert bungee.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), bungee.status
    h1, v1, y2 = h1.toDict(), v1.toDict(), y2.toDict()
    result = {
        case: {"t_phase_1": N * h1[case], "v_phase_1": v1[case, str(N)], "y_low": y2[case, str(N)]}
        for case in ("cord_75", "cord_1")
    }
    result["difference"] = result["cord_75"]["y_low"] - result["cord_1"]["y_low"]
    return result


if __name__ == "__main__":
    print(solve())
