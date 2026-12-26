"""Spider-Man swings from the Empire State Building and lets go (examples/spiderman.ipynb).

Phase 1 is a swing on an elastic web, phase 2 a free flight until the ground is reached; both have air resistance.
The notebook simulates given release times and then searches the time that maximises the horizontal distance. Here
the sweep is one equation system, and the best release time is a decision variable of a nonlinear program (local
optimum). The web never goes slack before the release in these runs, which is checked after the solve, so no switch
is needed in the spring force. Trapezoidal rule with 1000 steps per phase.
"""

import math

import gamspy as gp

N = 1000
HEIGHT, G, MASS, LENGTH, K = 381, 9.8, 76, 100, 40
DRAG = G / 60**2  # drag deceleration per v^2, from the terminal velocity of 60 m/s


class Swing:
    def __init__(self, releases):
        m = self.m = gp.Container()
        n = gp.Set(m, "n", records=range(N + 1), description="time grid of a phase")
        self.labels = [f"r{k}" for k in range(len(releases))]
        r = self.r = gp.Set(m, "r", records=self.labels, description="release times")
        p = gp.Set(m, "p", records=["swing", "fly"], description="phases")
        domain = [r, p, n]

        h = self.h = gp.Variable(m, "h", type="positive", domain=[r, p], description="step (s)")
        x, y, vx, vy = (gp.Variable(m, name, domain=domain) for name in ("x", "y", "vx", "vy"))
        ax, ay = (gp.Variable(m, name, domain=domain) for name in ("ax", "ay"))
        self.x, self.y = x, y
        web = self.web = gp.Variable(m, "web", type="positive", domain=[r, n], description="length of the web (m)")
        speed = gp.Variable(m, "speed", type="positive", domain=domain, description="speed (m/s)")

        stretched = gp.Equation(m, "stretched", domain=[r, n])
        stretched[r, n] = gp.math.sqr(web[r, n]) == gp.math.sqr(x[r, "swing", n]) + gp.math.sqr(
            y[r, "swing", n] - HEIGHT
        )
        norm = gp.Equation(m, "norm", domain=domain)
        norm[r, p, n] = speed[r, p, n] == gp.math.sqrt(1e-12 + gp.math.sqr(vx[r, p, n]) + gp.math.sqr(vy[r, p, n]))
        pull = K / MASS * (1 - LENGTH / web[r, n])  # spring deceleration per metre of web
        newton_x = gp.Equation(m, "newton_x", domain=domain)
        newton_y = gp.Equation(m, "newton_y", domain=domain)
        newton_x[r, p, n] = ax[r, p, n] == -DRAG * speed[r, p, n] * vx[r, p, n] - (pull * x[r, p, n]).where[p.first]
        newton_y[r, p, n] = (
            ay[r, p, n] == -G - DRAG * speed[r, p, n] * vy[r, p, n] - (pull * (y[r, p, n] - HEIGHT)).where[p.first]
        )
        for state, slope in ((x, vx), (y, vy), (vx, ax), (vy, ay)):
            step = gp.Equation(m, f"step_{state.name}", domain=domain)
            step[r, p, n].where[~n.last] = state[r, p, n.lead(1)] == state[r, p, n] + h[r, p] / 2 * (
                slope[r, p, n] + slope[r, p, n.lead(1)]
            )
            link = gp.Equation(m, f"link_{state.name}", domain=r)
            link[r] = state[r, "fly", "0"] == state[r, "swing", str(N)]

        angle = math.radians(270 - 45)
        x_0, y_0 = LENGTH * math.cos(angle), HEIGHT + LENGTH * math.sin(angle)
        s = (gp.Ord(n) - 1) / N
        turn = angle + math.pi / 2 * s
        web.lo[r, n] = 1
        web.l[r, n] = LENGTH + 10
        x.l[r, "swing", n] = LENGTH * gp.math.cos(turn)
        y.l[r, "swing", n] = HEIGHT + LENGTH * gp.math.sin(turn)
        x.l[r, "fly", n] = 100
        y.l[r, "fly", n] = 300 * (1 - s)
        vx.l[r, p, n] = 10
        vy.l[r, "fly", n] = -30
        speed.l[r, p, n] = 20
        x.fx[r, "swing", "0"] = x_0
        y.fx[r, "swing", "0"] = y_0
        vx.fx[r, "swing", "0"] = 0
        vy.fx[r, "swing", "0"] = 0
        y.fx[r, "fly", str(N)] = 0
        for label, time in zip(self.labels, releases):
            h.fx[label, "swing"] = time / N
        h.l[r, "fly"] = 8 / N

    def solve(self, **options):
        model = gp.Model(self.m, "swing_model", equations=self.m.getEquations(), **options)
        model.solve(solver="CONOPT", options=gp.Options(time_limit=100))
        good = (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique, gp.ModelStatus.OptimalLocal)
        assert model.status in good, model.status
        assert self.web.toDense().min() >= LENGTH - 1e-6, "the web goes slack"
        x = self.x.toDict()
        return [x[label, "fly", str(N)] for label in self.labels]


def solve():
    times = [3, 6, 9, 12, 15]
    ranges = Swing(times).solve(problem="CNS")

    best = Swing([9])
    best.h.lo["r0", "swing"], best.h.up["r0", "swing"] = 6 / N, 12 / N
    (objective,) = best.solve(problem="NLP", sense="max", objective=1 * best.x["r0", "fly", str(N)])
    return {
        "objective": objective,
        "release_time": N * best.h.toDict()["r0", "swing"],
        "sweep": ranges,
        "x_final": ranges[times.index(9)],
    }


if __name__ == "__main__":
    print(solve())
