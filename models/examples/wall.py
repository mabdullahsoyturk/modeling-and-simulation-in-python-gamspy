"""Heat flow through a wall with two thermal masses (examples/wall.ipynb).

The interior and exterior temperatures are measured every 5 minutes; the temperatures of the two masses and the
fluxes are computed with the parameters given in the notebook. The measurements are interpolated linearly, as in the
notebook, on a grid with a step of 75 s for the trapezoidal rule. Linear equation system.
"""

import csv

import gamspy as gp
import numpy as np
from _data import DATA

PARTS = 4  # steps between two measurements
STEP = 300 / PARTS  # s


def solve():
    with open(DATA / "DataOWall.csv") as file:
        rows = list(csv.DictReader(file))[2:]  # two rows with units and "Avg"
    points = PARTS * (len(rows) - 1) + 1
    grid = np.arange(points) / PARTS
    m = gp.Container()
    n = gp.Set(m, "n", records=range(points), description="time grid")
    T_int, T_ext = (
        gp.Parameter(m, name, domain=n, records=np.interp(grid, range(len(rows)), [float(row[name]) for row in rows]))
        for name in ("T_int", "T_ext")
    )
    R1, R2, R3 = 0.076, 0.272, 0.078  # m2 K / W
    C1, C2 = 212900, 113100  # J / (m2 K)

    T_C1 = gp.Variable(m, "T_C1", domain=n, description="temperature of the inner mass (C)")
    T_C2 = gp.Variable(m, "T_C2", domain=n, description="temperature of the outer mass (C)")
    Q_in = gp.Variable(m, "Q_in", domain=n, description="flux into the wall (W/m2)")
    Q_mid = gp.Variable(m, "Q_mid", domain=n, description="flux between the masses (W/m2)")
    Q_out = gp.Variable(m, "Q_out", domain=n, description="flux out of the wall (W/m2)")
    inner, middle, outer, step_1, step_2 = (
        gp.Equation(m, name, domain=n) for name in ("inner", "middle", "outer", "step_1", "step_2")
    )
    inner[n] = R1 * Q_in[n] == T_int[n] - T_C1[n]
    middle[n] = R2 * Q_mid[n] == T_C1[n] - T_C2[n]
    outer[n] = R3 * Q_out[n] == T_C2[n] - T_ext[n]
    after = n.lead(1)
    step_1[n].where[~n.last] = T_C1[after] == T_C1[n] + STEP / 2 / C1 * (
        Q_in[n] - Q_mid[n] + Q_in[after] - Q_mid[after]
    )
    step_2[n].where[~n.last] = T_C2[after] == T_C2[n] + STEP / 2 / C2 * (
        Q_mid[n] - Q_out[n] + Q_mid[after] - Q_out[after]
    )
    T_C1.fx["0"] = 16.11
    T_C2.fx["0"] = 15.27

    model = gp.Model(m, "wall", equations=m.getEquations(), problem="CNS")
    model.solve(solver="CONOPT")
    assert model.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), model.status
    times = [round(86400 / STEP), round(172800 / STEP), points - 1]
    values = {v.name: v.toDense() for v in (T_C1, T_C2, Q_in, Q_out)}
    return {name: [float(v[k]) for k in times] for name, v in values.items()}


if __name__ == "__main__":
    print(solve())
