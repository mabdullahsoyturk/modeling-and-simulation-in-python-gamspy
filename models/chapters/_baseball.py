"""Flight of a baseball with drag, used by chapters 22 and 23.

Trapezoidal rule with 400 steps. Launch angle, speed and step are variables; the caller fixes what is known.
Flights are indexed by a set, so that several of them can be computed together.
"""

import math

import gamspy as gp
from _ode import trapezoid

N = 400
G = 9.8
FOOT = 0.3048
SOLVED = (
    gp.ModelStatus.Solved,
    gp.ModelStatus.SolvedUnique,
    gp.ModelStatus.OptimalLocal,
    gp.ModelStatus.OptimalGlobal,
)


class Flights:
    def __init__(self, count=1, rho=1.2, C_d=0.33):
        """C_d is a number, or a function that maps the speed to an expression for the coefficient of drag."""
        m = self.m = gp.Container()
        n = self.n = gp.Set(m, "n", records=range(N + 1), description="time grid")
        f = self.f = gp.Set(m, "f", records=[f"f{k}" for k in range(count)], description="flights")
        self.last = str(N)

        self.h = h = gp.Variable(m, "h", type="positive", domain=f, description="step (s)")
        self.angle = angle = gp.Variable(m, "angle", domain=f, description="launch angle (rad)")
        self.speed = speed = gp.Variable(m, "speed", domain=f, description="launch speed (m/s)")
        self.x, self.y, self.vx, self.vy = (gp.Variable(m, name, domain=[f, n]) for name in ("x", "y", "vx", "vy"))
        x, y, vx, vy = self.x, self.y, self.vx, self.vy

        # drag deceleration = drag * C_d * |V| * V
        drag = rho * math.pi * (73e-3 / 2) ** 2 / 2 / 145e-3
        coefficient = C_d if callable(C_d) else lambda _: C_d

        def magnitude(i):
            return gp.math.sqrt(gp.math.sqr(vx[f, i]) + gp.math.sqr(vy[f, i]))

        def acceleration(v, gravity):
            return lambda i: -drag * coefficient(magnitude(i)) * magnitude(i) * v[f, i] - gravity

        motion = trapezoid(
            n,
            h,
            {
                x: lambda i: vx[f, i],
                y: lambda i: vy[f, i],
                vx: acceleration(vx, 0),
                vy: acceleration(vy, G),
            },
            over=f,
        )
        launch_x = gp.Equation(m, "launch_x", domain=f)
        launch_y = gp.Equation(m, "launch_y", domain=f)
        launch_x[f] = vx[f, "0"] == speed[f] * gp.math.cos(angle[f])
        launch_y[f] = vy[f, "0"] == speed[f] * gp.math.sin(angle[f])
        x.fx[f, "0"] = 0
        y.fx[f, "0"] = 1
        self.equations = [*motion, launch_x, launch_y]

    def guess(self, degrees=(45,), speed=40.0):
        """Start from the path without drag, as levels of all variables."""
        n, f = self.n, self.f
        angle = gp.Parameter(self.m, "angle0", domain=f, records=[(f"f{k}", d) for k, d in enumerate(degrees)])
        angle[f] = angle[f] * math.pi / 180
        self.angle.l[f] = angle[f]
        self.speed.l[f] = speed
        self.h.l[f] = 0.9 * 2 * speed * gp.math.sin(angle[f]) / G / N
        t = (gp.Ord(n) - 1) * self.h.l[f]
        inner = (gp.Ord(n) > 1) & (gp.Ord(n) <= N)
        self.x.l[f, n].where[inner] = 0.8 * speed * gp.math.cos(angle[f]) * t
        self.y.l[f, n].where[inner] = 1 + speed * gp.math.sin(angle[f]) * t - G / 2 * gp.math.sqr(t)
        self.vx.l[f, n] = 0.8 * speed * gp.math.cos(angle[f])
        self.vy.l[f, n] = speed * gp.math.sin(angle[f]) - G * t

    def solve(self, problem="CNS", sense=None, objective=None):
        if objective is not None:
            objective = 1 * objective
        flight = gp.Model(self.m, "flight", equations=self.equations, problem=problem, sense=sense, objective=objective)
        flight.solve(solver="CONOPT")
        good = (
            gp.ModelStatus.Solved,
            gp.ModelStatus.SolvedUnique,
            gp.ModelStatus.OptimalLocal,
            gp.ModelStatus.OptimalGlobal,
        )
        assert flight.status in good, flight.status
        return flight.objective_value if objective is not None else None

    def landing(self, k=0):
        """Final time, position and velocity of flight k."""
        at = (f"f{k}", self.last)
        x, y, vx, vy = (v.toDict()[at] for v in (self.x, self.y, self.vx, self.vy))
        return {"flight_time": N * self.h.toDict()[f"f{k}"], "x_dist": x, "y": y, "vx": vx, "vy": vy}


def range_of(degrees=45, speed=40, **parameters):
    """Flight until the ball reaches the ground."""
    flights = Flights(**parameters)
    flights.guess([degrees], speed)
    flights.angle.fx["f0"] = math.radians(degrees)
    flights.speed.fx["f0"] = speed
    flights.y.fx["f0", flights.last] = 0
    flights.solve()
    return flights.landing()
