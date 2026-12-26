"""Trapezoidal rule as GAMSPy equations (the same file is in chapters/ and examples/)."""

import gamspy as gp


def trapezoid(n, h, slopes, over=None):
    """Discretise d(state)/dt = slope on the ordered set n with step h.

    slopes maps each state variable to a function that returns its derivative at a grid point:

        state[n+1] = state[n] + h/2 * (slope(n) + slope(n+1))

    With `over`, a set that indexes independent simulations, states are indexed by (over, n) and h by over.
    """
    equations = []
    for state, slope in slopes.items():
        if over is None:
            step = gp.Equation(n.container, f"step_{state.name}", domain=n)
            step[n].where[~n.last] = state[n.lead(1)] == state[n] + h / 2 * (slope(n) + slope(n.lead(1)))
        else:
            step = gp.Equation(n.container, f"step_{state.name}", domain=[over, n])
            step[over, n].where[~n.last] = state[over, n.lead(1)] == state[over, n] + h[over] / 2 * (
                slope(n) + slope(n.lead(1))
            )
        equations.append(step)
    return equations
