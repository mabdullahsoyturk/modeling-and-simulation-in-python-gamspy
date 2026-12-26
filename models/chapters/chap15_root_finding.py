"""Roots of a cubic in given brackets (chapters/chap15.ipynb).

The brackets of root_scalar become bounds.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    k = gp.Set(m, "k", records=["first", "second"])
    x = gp.Variable(m, "x", domain=k)
    root = gp.Equation(m, "root", domain=k)
    root[k] = (x[k] - 1) * (x[k] - 2) * (x[k] - 3) == 0
    x.lo["first"], x.up["first"], x.l["first"] = 1.5, 2.5, 1.6
    x.lo["second"], x.up["second"], x.l["second"] = 2.5, 3.5, 3.4

    cubic = gp.Model(m, "cubic", equations=[root], problem="CNS")
    cubic.solve(solver="CONOPT")
    assert cubic.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), cubic.status
    x = x.toDict()
    return {"roots": [x["first"], x["second"]]}


if __name__ == "__main__":
    print(solve())
