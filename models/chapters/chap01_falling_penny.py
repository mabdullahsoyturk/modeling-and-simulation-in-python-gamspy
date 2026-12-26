"""Penny dropped from the Empire State Building without air resistance (chapters/chap01.ipynb).

Distance fallen after 3.4 s, and time and speed at the sidewalk. The time is a free variable that is
determined by the height of the building.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    a = gp.Parameter(m, "a", records=9.8, description="acceleration of gravity (m/s2)")
    height = gp.Parameter(m, "height", records=381, description="height of the building (m)")

    case = gp.Set(m, "case", records=["given_time", "given_height"])
    t = gp.Variable(m, "t", type="positive", domain=case, description="time (s)")
    x = gp.Variable(m, "x", domain=case, description="distance fallen (m)")
    v = gp.Variable(m, "v", domain=case, description="speed (m/s)")
    distance = gp.Equation(m, "distance", domain=case)
    speed = gp.Equation(m, "speed", domain=case)
    distance[case] = x[case] == a * gp.math.sqr(t[case]) / 2
    speed[case] = v[case] == a * t[case]

    t.fx["given_time"] = 3.4
    x.fx["given_height"] = height
    t.l["given_height"] = 1

    penny = gp.Model(m, "penny", equations=m.getEquations(), problem="CNS")
    penny.solve(solver="CONOPT")
    assert penny.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), penny.status
    x, t, v = x.toDict(), t.toDict(), v.toDict()
    return {"x": x["given_time"], "t": t["given_height"], "v": v["given_height"]}


if __name__ == "__main__":
    print(solve())
