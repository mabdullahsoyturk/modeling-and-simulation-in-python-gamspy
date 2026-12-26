"""Low-pass filter: output ratio and phase offset for 9 frequencies (examples/filter.ipynb).

The notebook simulates four cycles from V_out = 0 and estimates amplitude and phase from the result. Here the
periodic steady state is computed directly: one cycle is discretised with the trapezoidal rule (400 steps) and
closed with a circular lead. Amplitude and phase follow from the first harmonic of V_out.
"""

import math

import gamspy as gp

N = 400


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=range(N), description="points of one cycle")
    f = gp.Set(m, "f", records=[f"f{k}" for k in range(9)], description="frequencies 1 to 10000 Hz")
    tau = 1e6 * 1e-9  # R1 * C1 (s)
    ratio = gp.Parameter(m, "ratio", domain=f, description="step / (2 tau)")
    ratio[f] = 1 / (10 ** ((gp.Ord(f) - 1) / 2)) / N / (2 * tau)
    angle = gp.Parameter(m, "angle", domain=n)
    angle[n] = 2 * math.pi * (gp.Ord(n) - 1) / N
    V_in = gp.Parameter(m, "V_in", domain=n, description="input (V)")
    V_in[n] = 5 * gp.math.cos(angle[n])

    V_out = gp.Variable(m, "V_out", domain=[f, n], description="output (V)")
    cosine = gp.Variable(m, "cosine", domain=f, description="cosine part of the output")
    sine = gp.Variable(m, "sine", domain=f, description="sine part of the output")
    after = n.lead(1, "circular")
    step = gp.Equation(m, "step", domain=[f, n])
    part_cosine = gp.Equation(m, "part_cosine", domain=f)
    part_sine = gp.Equation(m, "part_sine", domain=f)
    step[f, n] = V_out[f, after] - V_out[f, n] == ratio[f] * (V_in[n] - V_out[f, n] + V_in[after] - V_out[f, after])
    part_cosine[f] = cosine[f] == 2 / N * gp.Sum(n, V_out[f, n] * gp.math.cos(angle[n]))
    part_sine[f] = sine[f] == 2 / N * gp.Sum(n, V_out[f, n] * gp.math.sin(angle[n]))

    circuit = gp.Model(m, "circuit", equations=m.getEquations(), problem="CNS")
    circuit.solve(solver="CONOPT")
    assert circuit.status in (gp.ModelStatus.Solved, gp.ModelStatus.SolvedUnique), circuit.status
    pairs = list(zip(cosine.toDense(), sine.toDense()))
    return {
        "ratios": [math.hypot(a, b) / 5 for a, b in pairs],
        "offsets": [math.degrees(math.atan2(-b, a)) for a, b in pairs],
    }


if __name__ == "__main__":
    print(solve())
