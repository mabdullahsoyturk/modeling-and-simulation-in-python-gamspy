"""Total infections as a function of the contact number beta / gamma (chapters/chap14.ipynb).

Simulated values come from the sweep in _sir.py. The analytic relation between the contact number c and the
final fraction of susceptibles, c (s - 1) = log(s), is solved for 50 values of s.
"""

import gamspy as gp
from _sir import sweep


def contact_numbers(fractions):
    m = gp.Container()
    k = gp.Set(m, "k", records=range(len(fractions)))
    s_inf = gp.Parameter(m, "s_inf", domain=k, records=list(enumerate(fractions)), description="final susceptibles")
    c = gp.Variable(m, "c", domain=k, description="contact number")
    relation = gp.Equation(m, "relation", domain=k)
    relation[k] = c[k] * (s_inf[k] - 1) == gp.math.log(s_inf[k])
    analysis = gp.Model(m, "analysis", equations=[relation], problem="CNS")
    analysis.solve(solver="CONOPT")
    assert analysis.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), analysis.status
    return [value for _, value in sorted(c.toDict().items(), key=lambda item: int(item[0]))]


def solve():
    total, _ = sweep(betas=[0.1 * k for k in range(1, 12)], gammas=[0.2, 0.4, 0.6, 0.8])
    fractions = [0.003 + k * (0.99 - 0.003) / 49 for k in range(50)]
    return {"total_infected": total, "contact_number": contact_numbers(fractions)}


if __name__ == "__main__":
    print(solve())
