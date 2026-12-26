"""Falling penny with a terminal velocity of 29 m/s, exercises 5 and 6 (chapters/chap01.ipynb).

Exercise 5: the penny moves at terminal velocity all the way. Exercise 6: it accelerates with g until it
reaches terminal velocity and then keeps that speed. All unknowns are found by one equation system.
"""

import gamspy as gp


def solve():
    m = gp.Container()
    a = gp.Parameter(m, "a", records=9.8)
    height = gp.Parameter(m, "height", records=381)
    v_term = gp.Parameter(m, "v_term", records=29)

    t_constant = gp.Variable(m, "t_constant", description="fall time at terminal velocity")
    t_reach = gp.Variable(m, "t_reach", description="time until terminal velocity is reached")
    x_reach = gp.Variable(m, "x_reach", description="distance fallen until then")
    t_total = gp.Variable(m, "t_total", description="fall time with both phases")

    constant = gp.Equation(m, "constant", definition=v_term * t_constant == height)
    reach = gp.Equation(m, "reach", definition=a * t_reach == v_term)
    fallen = gp.Equation(m, "fallen", definition=x_reach == a * gp.math.sqr(t_reach) / 2)
    rest = gp.Equation(m, "rest", definition=x_reach + v_term * (t_total - t_reach) == height)

    penny = gp.Model(m, "penny", equations=[constant, reach, fallen, rest], problem="CNS")
    penny.solve(solver="CONOPT")
    assert penny.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), penny.status
    return {
        "t_constant_velocity": float(t_constant.toValue()),
        "t_reach": float(t_reach.toValue()),
        "x_reach": float(x_reach.toValue()),
        "t_total": float(t_total.toValue()),
    }


if __name__ == "__main__":
    print(solve())
