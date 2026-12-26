"""Rolling 47 m of toilet paper at constant angular velocity (chapters/chap24.ipynb).

Trapezoidal rule with 100 steps, which is exact here because the length is quadratic in time. The end time is
determined by the event y = L. The analytic constant k of the chapter is computed as well.
"""

import math

import gamspy as gp
from _ode import trapezoid

N = 100
R_MIN, R_MAX, LENGTH, OMEGA = 0.02, 0.055, 47, 300


def roll(linear_velocity=None):
    """Roll the paper with angular velocity OMEGA, or with a constant linear velocity."""
    m = gp.Container()
    n = gp.Set(m, "n", records=range(N + 1), description="time grid")
    k = gp.Parameter(m, "k", description="increase of the radius per radian (m)")
    k[...] = (R_MAX - R_MIN) / (LENGTH / ((R_MAX + R_MIN) / 2))

    h = gp.Variable(m, "h", type="positive", description="step (s)")
    theta = gp.Variable(m, "theta", domain=n, description="angle (rad)")
    y = gp.Variable(m, "y", domain=n, description="length rolled up (m)")
    r = gp.Variable(m, "r", domain=n, description="radius (m)")

    def omega(i):
        return OMEGA if linear_velocity is None else linear_velocity / r[i]

    trapezoid(n, h, {theta: omega, y: lambda i: r[i] * omega(i), r: lambda i: k * omega(i)})
    theta.fx["0"] = 0
    y.fx["0"] = 0
    r.lo[n] = R_MIN / 2
    r.fx["0"] = R_MIN
    y.fx[str(N)] = LENGTH
    r.l[n] = R_MIN + (R_MAX - R_MIN) * (gp.Ord(n) - 1) / N
    h.l = 4 / N

    paper = gp.Model(m, "paper", equations=m.getEquations(), problem="CNS")
    paper.solve(solver="CONOPT")
    assert paper.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), paper.status
    return float(h.toValue()), theta.toDense(), y.toDense(), r.toDense()


def solve():
    h, theta, y, r = roll()
    return {
        "t_end": N * h,
        "r_end": r[-1],
        "rotations": theta[-1] / (2 * math.pi),
        "k": (R_MAX**2 - R_MIN**2) / (2 * LENGTH),
        "max_linear_velocity": (y[-1] - y[-2]) / h,
    }


if __name__ == "__main__":
    print(solve())
