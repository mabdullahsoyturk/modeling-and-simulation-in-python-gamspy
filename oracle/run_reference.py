"""Run the ModSimPy notebooks and record their results in oracle/expected.json.

    python oracle/run_reference.py <checkout of AllenDowney/ModSimPy> [part ...]

Each function below executes one notebook with the unmodified modsim.py (see _notebook.py and _setup.py)
and returns entries for expected.json. "executed" values come from code in the notebook; "derived" values
come from exercises, solved here with the functions of the notebook and modsim.py, or from closed forms.
"""

import contextlib
import io
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from math import atan, degrees, log, pi, sqrt
from pathlib import Path

import _setup
import numpy as np
from _notebook import Notebook

ROOT = Path(__file__).resolve().parent.parent
ODE = "ODE reference: run_solve_ivp with rtol=1e-9; the port uses a fixed grid, hence the tolerance."


def entry(source, kind, expected, note=None, **tolerances):
    result = {"source": source, "kind": kind}
    if note:
        result["note"] = note
    return {**result, **tolerances, "expected": expected}


def floats(values):
    return [float(v) for v in values]


def population_data(U):
    """Write data/world_population.csv and data/population_projections.csv (US Census and UN columns)."""
    nb = Notebook(U, "chapters/chap08")
    table = nb("table2")[["census", "un"]]
    table.to_csv(ROOT / "data/world_population.csv", index_label="year")
    nb("table3")[["census", "un"]].to_csv(ROOT / "data/population_projections.csv", index_label="year")
    return {}


def chap01(U):
    nb = Notebook(U, "chapters/chap01", stop=37)
    source = "chapters/chap01.ipynb"
    t1 = 29 / 9.8
    return {
        "chapters/chap01_falling_penny": entry(
            source, "executed", {"x": float(nb("x")), "t": float(nb("t")), "v": float(nb("v"))}
        ),
        "chapters/chap01_exercises_5_6": entry(
            source,
            "derived",
            {"t_constant_velocity": 381 / 29, "t_reach": t1, "t_total": t1 + (381 - 29 * t1 / 2) / 29},
            "closed form",
        ),
    }


def chap05(U):
    nb = Notebook(U, "chapters/chap05")
    census, results = nb("census"), nb("results")
    growth = (census[2016] - census[1970]) / 46
    simulated = census[1950] + growth * (census.index - 1950)
    late = census.index >= 1970
    offset = float((census - simulated)[late].mean())
    source = "chapters/chap05.ipynb"
    return {
        "chapters/chap05_linear_growth": entry(
            source, "executed", {"annual_growth": float(nb("annual_growth")), "p_1980": float(results[1980])}
        ),
        "chapters/chap05_exercise_1": entry(
            source,
            "derived",
            {
                "annual_growth": float(growth),
                "offset": offset,
                "objective": float(((census - simulated - offset)[late] ** 2).sum()),
            },
            "least-squares constant is the mean residual, computed with pandas",
        ),
    }


def chap06(U):
    nb = Notebook(U, "chapters/chap06")
    modsim, census, run, system = sys.modules["modsim"], nb("census"), nb("run_simulation"), nb("system")

    def growth(t, pop, system):
        return (system.alpha1 if t < 1980 else system.alpha2) * pop

    def errors(alphas):
        return run(system.set(alpha1=alphas[0], alpha2=alphas[1]), growth) - census

    alphas, details = modsim.leastsq(errors, [0.018, 0.015], ftol=1e-14, xtol=1e-14)
    source = "chapters/chap06.ipynb"
    results = nb("results")
    return {
        "chapters/chap06_proportional_growth": entry(
            source, "executed", {"p_1980": float(results[1980]), "p_2016": float(results[2016])}
        ),
        "chapters/chap06_exercise_1": entry(
            source,
            "derived",
            {"alpha1": float(alphas[0]), "alpha2": float(alphas[1]), "objective": float((errors(alphas) ** 2).sum())},
            "modsim.leastsq on the run_simulation function of the notebook",
            rtol=1e-5,
        ),
    }


def chap07(U):
    nb = Notebook(U, "chapters/chap07", stop=39)
    system, run, growth = nb("system"), nb("run_simulation"), nb("growth_func_quad")
    results = nb("results")
    capacity = float(nb("-system.alpha / system.beta"))
    source = "chapters/chap07.ipynb"
    final = [float(run(system.set(p_0=float(p)), growth)[2016]) for p in range(1, 26)]
    return {
        "chapters/chap07_quadratic_growth": entry(
            source,
            "executed",
            {"p_1980": float(results[1980]), "p_2016": float(results[2016]), "equilibrium": capacity},
        ),
        "chapters/chap07_exercises": entry(
            source,
            "derived",
            {"r": float(system.alpha), "K": capacity, "p_2016": final},
            "run_simulation and growth_func_quad of the notebook with p_0 = 1..25 billion",
        ),
    }


def chap08(U):
    nb = Notebook(U, "chapters/chap08")
    results, system, alpha = nb("results"), nb("system"), nb("alpha_func")
    declining = nb("run_simulation")(
        system.set(t_0=1960, p_0=nb("census")[1960]), lambda t, pop, system: alpha(t) * pop
    )
    source = "chapters/chap08.ipynb"
    return {
        "chapters/chap08_projection": entry(
            source, "executed", {"p_2050": float(results[2050]), "p_2100": float(results[2100])}
        ),
        "chapters/chap08_exercise_1": entry(
            source,
            "derived",
            {"p_2050": float(declining[2050]), "p_2100": float(declining[2100])},
            "run_simulation and alpha_func of the notebook, 1960 to 2100",
        ),
    }


def chap09(U):
    nb = Notebook(U, "chapters/chap09")
    values = {nb("K"): 0.025 / 0.0018, nb("p_0"): 2.557628654, nb("r"): 0.025}
    curve = nb("logistic").subs(values)
    return {
        "chapters/chap09_logistic_growth": entry(
            "chapters/chap09.ipynb",
            "executed",
            {f"p_{year}": float(curve.subs(nb("t"), year - 1950)) for year in (1980, 2016, 2100)},
            "SymPy solution of the notebook evaluated with the parameters of chapter 7; the port integrates the "
            "differential equation by the trapezoidal rule, hence the tolerance",
            rtol=1e-5,
        )
    }


def chap11(U):
    nb = Notebook(U, "chapters/chap11")
    final = nb("results").iloc[-1]
    exercise = nb("run_simulation")(nb("make_system")(1 / 4, 1 / 5), nb("update_func"))
    source = "chapters/chap11.ipynb"
    return {
        "chapters/chap11_sir": entry(source, "executed", {k: float(final[k]) for k in "sir"}),
        "chapters/chap11_exercise_1": entry(
            source,
            "derived",
            {"total_infected": float(exercise.s.iloc[0] - exercise.s.iloc[-1])},
            "run_simulation of the notebook with the parameters of the exercise",
        ),
    }


def chap12(U):
    nb = Notebook(U, "chapters/chap12")
    return {
        "chapters/chap12_vaccination": entry(
            "chapters/chap12.ipynb", "executed", {"total_infected": floats(nb("infected_sweep"))}
        )
    }


def chap13(U):
    nb = Notebook(U, "chapters/chap13")
    frame = nb("frame")

    def error(beta):
        system = nb("make_system")(beta, 1 / 2)
        return nb("calc_total_infected")(nb("run_simulation")(system, nb("update_func")), system) - 0.4

    beta = sys.modules["modsim"].root_scalar(error, bracket=[0.4, 0.9]).root
    source = "chapters/chap13.ipynb"
    return {
        "chapters/chap13_sweep_beta_gamma": entry(
            source, "executed", {"total_infected": [floats(row) for row in frame.values]}
        ),
        "chapters/chap13_exercise_1": entry(
            source,
            "derived",
            {"beta": float(beta), "time_between_contacts": float(1 / beta)},
            "root_scalar on the simulation of the notebook",
        ),
    }


def chap14(U):
    nb = Notebook(U, "chapters/chap14")
    make, run, update = nb("make_system"), nb("run_simulation"), nb("update_func")
    peak = [[float(run(make(b, g), update).i.max()) for g in nb("gamma_array")] for b in nb("beta_array")]
    source = "chapters/chap14.ipynb"
    return {
        "chapters/chap14_contact_number": entry(
            source,
            "executed",
            {
                "total_infected": [floats(row) for row in nb("frame").values],
                "contact_number": floats(nb("c_array")),
            },
        ),
        "chapters/chap14_exercises_2_3": entry(
            source,
            "derived",
            {"contact_number": log(0.74) / (0.74 - 1), "peak_infected": peak},
            "exercise 2: closed form; exercise 3: simulation functions of the notebook",
        ),
    }


def chap15(U):
    nb = Notebook(U, "chapters/chap15")
    milk = nb("make_system")(T_init=5, volume=50, r=0.1, t_end=15)
    nb("run_simulation")(milk, nb("change_func"))
    trial = float(milk.T_final)

    def error(r, system):
        system.r = r
        nb("run_simulation")(system, nb("change_func"))
        return system.T_final - 20

    root = sys.modules["modsim"].root_scalar(error, milk, bracket=[0.1, 0.2]).root
    cubic = [nb("root_scalar")(nb("func"), bracket=b).root for b in ([1.5, 2.5], [2.5, 3.5])]
    source = "chapters/chap15.ipynb"
    return {
        "chapters/chap15_coffee_cooling": entry(
            source, "executed", {"T_final": float(nb("results").iloc[-1]), "r_coffee": float(nb("r_coffee"))}
        ),
        "chapters/chap15_root_finding": entry(source, "executed", {"roots": floats(cubic)}),
        "chapters/chap15_exercises": entry(
            source,
            "derived",
            {"T_final": trial, "r_milk": float(root)},
            "run_simulation and root_scalar as in the chapter, with the data of the milk",
        ),
    }


def chap16(U):
    nb = Notebook(U, "chapters/chap16")
    sweep = floats(nb("sweep"))
    r_coffee = float(nb("r_coffee2"))
    nb.ns["coffee"].r = nb("r_coffee")
    nb.ns["milk"].r = 0
    fridge = [float(nb("run_and_mix")(float(t), 30)) for t in np.linspace(0, 30, 11)]
    source = "chapters/chap16.ipynb"
    return {
        "chapters/chap16_adding_milk": entry(
            source,
            "executed",
            {
                "mix_first": float(nb("mix_first").T_final),
                "mix_last": float(nb("mix_last").T_final),
                "sweep": sweep,
                "best_time": float(3 * np.argmax(sweep)),
                "r_coffee": r_coffee,
            },
        ),
        "chapters/chap16_exercises": entry(
            source,
            "derived",
            {"r_milk": log((5 - 22) / (20 - 22)) / 15, "sweep": fridge, "best_time": float(3 * np.argmax(fridge))},
            "exercise 1: closed form; exercise 2: run_and_mix of the notebook with r = 0 for the milk",
        ),
    }


def chap18(U):
    nb = Notebook(U, "chapters/chap18")
    euler, ode = nb("results"), nb("results2")
    fine = nb("run_simulation")(nb("system").set(dt=1), nb("update_func"))
    difference = ((euler.G - fine.G) / fine.G).abs().dropna()
    times = [20, 60, 182]
    source = "chapters/chap18.ipynb"
    return {
        "chapters/chap18_glucose_minimal_model": entry(
            source,
            "executed",
            {
                "euler": {"G": floats(euler.G[times]), "X": floats(euler.X[times])},
                "ode": {"G": floats(ode.G[times]), "X": floats(ode.X[times])},
            },
            ODE,
            rtol=5e-5,
        ),
        "chapters/chap18_exercise_1": entry(
            source,
            "derived",
            {"G": floats(fine.G[times]), "max_relative_error": float(difference.max())},
            "run_simulation of the notebook with dt=1",
        ),
    }


def chap20(U):
    modsim = sys.modules["modsim"]
    first = Notebook(U, "chapters/chap20", stop=30)
    nb = Notebook(U, "chapters/chap20")
    G, sun, r_0, r_end = 6.6743e-11, 1.989e30, 147.09e9, 6.957e8 + 6.371e6

    def slope(t, state, system):
        r, v = state
        return v, -G * sun / r**2

    def contact(t, state, system):
        r, v = state
        return r - r_end

    system = modsim.System(init=modsim.State(r=r_0, v=0), t_end=1e7)
    results, _ = modsim.run_solve_ivp(system, slope, events=contact)
    source = "chapters/chap20.ipynb"
    return {
        "chapters/chap20_dropping_pennies": entry(
            source,
            "executed",
            {
                "y_10": float(first("results").iloc[-1].y),
                "t_end": float(nb("t_end")),
                "v_end": float(nb("results").iloc[-1].v),
            },
        ),
        "chapters/chap20_exercise_1": entry(
            source,
            "derived",
            {"days": float(results.index[-1] / 86400), "v_end": float(results.iloc[-1, 1])},
            "run_solve_ivp with an event at contact. " + ODE,
            rtol=5e-5,
        ),
    }


def chap21(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "chapters/chap21")
    params, make, slope, event = nb("params"), nb("make_system"), nb("slope_func"), nb("event_func")

    def drop(params):
        return modsim.run_solve_ivp(make(params), slope, events=event)[0]

    fast = drop(params.set(v_init=-30))
    quarter = params.set(mass=5.67e-3, diameter=24.26e-3)
    v_term = modsim.root_scalar(lambda v: drop(quarter.set(v_term=v)).index[-1] - 19.1, bracket=[18, 25]).root
    source = "chapters/chap21.ipynb"
    return {
        "chapters/chap21_penny_drag": entry(
            source,
            "executed",
            {
                "C_d": float(nb("system").C_d),
                "t_sidewalk": float(nb("t_sidewalk")),
                "v_sidewalk": float(nb("results").iloc[-1].v),
            },
            ODE,
            rtol=5e-5,
        ),
        "chapters/chap21_exercises": entry(
            source,
            "derived",
            {
                "t_fast": float(fast.index[-1]),
                "v_fast": float(fast.iloc[-1].v),
                "v_term": float(v_term),
                "C_d": float(make(quarter.set(v_term=v_term)).C_d),
            },
            "functions of the notebook with the data of the exercises. " + ODE,
            rtol=5e-5,
        ),
    }


def chap22(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "chapters/chap22")
    slope, event = nb("slope_func"), nb("event_func")
    final = nb("final_state")

    def x_dist(system, slope=slope):
        results, _ = modsim.run_solve_ivp(system, slope, events=event)
        return {"x_dist": float(results.iloc[-1].x), "flight_time": float(results.index[-1])}

    drag = nb("drag_interp")

    def slope_variable(t, state, system):
        x, y, vx, vy = state
        speed = sqrt(vx**2 + vy**2)
        return slope(t, state, system.set(C_d=float(drag(speed))))

    source = "chapters/chap22.ipynb"
    return {
        "chapters/chap22_baseball": entry(
            source,
            "executed",
            {
                "flight_time": float(nb("flight_time")),
                "x_dist": float(nb("x_dist")),
                "speed": float(np.hypot(final.vx, final.vy)),
                "angle": degrees(atan(final.vy / final.vx)),
            },
            ODE,
            rtol=5e-5,
        ),
        "chapters/chap22_exercises_1_2": entry(
            source,
            "derived",
            {"no_drag": x_dist(nb("system2")), "denver": x_dist(nb("system3"))},
            "systems and functions of the notebook. " + ODE,
            rtol=5e-5,
        ),
        "chapters/chap22_exercise_3": entry(
            source,
            "derived",
            x_dist(nb("system"), slope_variable),
            "slope_func and drag_interp of the notebook combined. " + ODE,
            rtol=5e-5,
        ),
    }


def chap23(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "chapters/chap23")
    params, make, slope = nb("params"), nb("make_system"), nb("slope_func")

    def wall(t, state, system):
        x, y, vx, vy = state
        return x - system.wall_distance

    def height(angle, params):
        results, _ = modsim.run_solve_ivp(make(params.set(angle=angle)), slope, events=wall)
        return results.iloc[-1].y

    def best(speed):
        return modsim.maximize_scalar(height, params.set(speed=speed), bounds=[20, 70])

    speed = modsim.root_scalar(lambda v: best(v).fun - params.wall_height, bracket=[38, 45], xtol=1e-9).root
    source = "chapters/chap23.ipynb"
    return {
        "chapters/chap23_optimal_range": entry(
            source,
            "executed",
            {"sweep": floats(nb("sweep")), "objective": float(nb("res").fun)},
            "maximize_scalar with xatol=1e-9. " + ODE,
            rtol=5e-5,
        ),
        "chapters/chap23_exercise_1": entry(
            source,
            "derived",
            {"height_40": float(best(40).fun), "objective": float(speed)},
            "nested root_scalar and maximize_scalar as outlined in the exercise. " + ODE,
            rtol=5e-5,
        ),
    }


def chap24(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "chapters/chap24")
    v_max, k = float(nb("max_linear_velocity")), nb("k_est")
    system = nb("system")

    def slope(t, state, system):
        theta, y, r = state
        omega = v_max / r
        return omega, v_max, k * omega

    constant, _ = modsim.run_solve_ivp(system, slope, events=nb("event_func"))
    final = nb("final_state")
    source = "chapters/chap24.ipynb"
    return {
        "chapters/chap24_toilet_paper": entry(
            source,
            "executed",
            {
                "t_end": float(nb("results").index[-1]),
                "r_end": float(final.r),
                "rotations": float(nb("rotations")),
                "k": float(nb("k")),
            },
        ),
        "chapters/chap24_exercise_1": entry(
            source,
            "derived",
            {"max_linear_velocity": v_max, "t_end": float(constant.index[-1]), "r_end": float(constant.iloc[-1].r)},
            "run_solve_ivp with the slope function asked for in the exercise. " + ODE,
            rtol=5e-5,
        ),
    }


def chap25(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "chapters/chap25")
    run, system3 = nb("run_two_phases"), nb("system3")
    remaining = float(nb("remaining_angle"))

    def error(force, system):
        return run(force, system.torque_friction, system).iloc[-1].theta - remaining

    force = modsim.root_scalar(error, system3, bracket=[1, 3]).root
    source = "chapters/chap25.ipynb"
    phase1, final = nb("results1"), nb("results2")
    return {
        "chapters/chap25_turntable": entry(
            source,
            "executed",
            {
                "t_push": float(phase1.index[-1]),
                "t_stop": float(final.index[-1]),
                "theta_stop": float(final.iloc[-1].theta),
                "friction": float(nb("actual_friction")),
            },
        ),
        "chapters/chap25_exercise_1": entry(
            source,
            "derived",
            {"force": float(force)},
            "root_scalar on run_two_phases of the notebook",
        ),
    }


def chap27(U):
    nb = Notebook(U, "chapters/chap27", stop=16)
    return {
        "chapters/chap27_under_the_hood": entry(
            "chapters/chap27.ipynb", "executed", {"y_3": float(nb("results").iloc[-1].y)}, ODE, rtol=1e-5
        )
    }


def bungee1(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "examples/bungee1")
    make, slope, event, params = nb("make_system"), nb("slope_func"), nb("event_func"), nb("params")
    results = nb("results")

    def lowest(length, params):
        return modsim.run_solve_ivp(make(params.set(L=length)), slope, events=event)[0].iloc[-1].y

    length = modsim.root_scalar(lowest, params, bracket=[25, 40]).root
    source = "examples/bungee1.ipynb"
    low = results.iloc[-1]
    return {
        "examples/bungee1": entry(
            source,
            "executed",
            {
                "t_low": float(results.index[-1]),
                "y_low": float(low.y),
                "max_acceleration": float(slope(0, low, nb("system"))[1]),
            },
            ODE,
            rtol=5e-5,
        ),
        "examples/bungee1_exercise": entry(
            source, "derived", {"L": float(length)}, "root_scalar as asked in the exercise. " + ODE, rtol=5e-5
        ),
    }


def bungee2(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "examples/bungee2")

    def turning(t, state, system):
        y, v = state
        return v

    turning.direction = 1

    def two_phases(params):
        system = nb("make_system")(params)
        one, _ = modsim.run_solve_ivp(system, nb("slope_func1"), events=nb("event_func1"))
        system = system.set(t_0=one.index[-1], init=one.iloc[-1])
        two, _ = modsim.run_solve_ivp(system, nb("slope_func2"), events=turning)
        return {
            "t_phase_1": float(one.index[-1]),
            "v_phase_1": float(one.iloc[-1].v),
            "y_low": float(two.iloc[-1].y),
        }

    return {
        "examples/bungee2": entry(
            "examples/bungee2.ipynb",
            "executed",
            {"cord_75": two_phases(nb("params")), "cord_1": two_phases(nb("params_no_cord"))},
            "phase 2 stopped at the lowest point by an event on the velocity. The notebook passes the height above "
            "ground to cord_acc, whose formula expects the position relative to the attachment point; kept as is. "
            + ODE,
            rtol=5e-5,
        )
    }


def filter_(U):
    nb = Notebook(U, "examples/filter")
    omega_tau = [2 * pi * f * nb("system").tau for f in nb("fs")]
    return {
        "examples/filter": entry(
            "examples/filter.ipynb",
            "derived",
            {
                "ratios": [1 / sqrt(1 + float(w) ** 2) for w in omega_tau],
                "offsets": [degrees(atan(-float(w))) for w in omega_tau],
            },
            "closed form given in the notebook; the port discretises one period, hence the tolerance",
            rtol=1e-4,
        )
    }


def glucose(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "examples/glucose")
    data = nb("data")

    def sse(params):
        return float((nb("error_func")(params, data) ** 2).sum())

    # The finite-difference step of leastsq has to be larger than the error of the ODE solver.
    starts = [(270, 0.02, 0.02, 1.5e-05), (250, 0.03, 0.03, 1e-05)]
    best, other = (modsim.leastsq(nb("error_func"), start, data, epsfcn=1e-8)[0] for start in starts)
    names = ["G0", "k1", "k2", "k3"]
    source = "examples/glucose.ipynb"
    return {
        "examples/glucose": entry(
            source,
            "executed",
            {"objective": sse(best), **dict(zip(names, floats(best)))},
            "local optimum, as with leastsq. " + ODE,
            rtol=1e-3,
        ),
        "examples/glucose_exercise": entry(
            source,
            "derived",
            {"objectives": [sse(best), sse(other)]},
            "leastsq from the first two starting points. From the third one, (300, 0.01, 0.01, 2e-5), leastsq stops at "
            "a poor local optimum with negative k3 (sum of squares 1149), so it is not compared. " + ODE,
            rtol=1e-4,
        ),
    }


def hiv(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "examples/hiv_model", stop=12)
    gamma, mu, tau, beta, p, alpha, sigma, delta, pi_ = (
        nb(k) for k in ("gamma", "mu", "tau", "beta", "p", "alpha", "sigma", "delta", "pi")
    )

    def slope(t, state, system):
        R, L, E, V = state
        infected = beta * R * V
        return (
            gamma * tau - mu * R - infected,
            p * infected - mu * L - alpha * L,
            (1 - p) * infected + alpha * L - delta * E,
            pi_ * E - sigma * V,
        )

    start = slope(0, nb("init"), nb("system"))
    assert np.allclose(start, [-2.16e-08, 2.16e-09, 1.944e-08, -8e-07], rtol=1e-2)  # values given in the notebook
    results, _ = modsim.run_solve_ivp(nb("system"), slope, atol=1e-15)
    return {
        "examples/hiv_model": entry(
            "examples/hiv_model.ipynb",
            "derived",
            {f"day_{t}": {k: float(results[k][t]) for k in "RLEV"} for t in (20, 40, 120)},
            "run_solve_ivp with the slope function asked for in the exercise. " + ODE,
            rtol=5e-5,
        )
    }


def insulin(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "examples/insulin")
    data = nb("data")
    glucose = modsim.interpolate(data.glucose)

    def simulate(params):
        I0, k, gamma, G_T = params

        def slope(t, state, system):
            (level,) = state
            return [-k * level + gamma * (glucose(t) - G_T) * t]

        system = modsim.System(init=modsim.State(I=I0), t_0=0, t_end=182)
        return modsim.run_solve_ivp(system, slope, t_eval=data.index)[0].I

    def errors(params):
        return (simulate(params) - data.insulin).iloc[3:]

    best, _ = modsim.leastsq(errors, nb("params"), epsfcn=1e-8)
    first = simulate(nb("params"))
    phi_1 = (data.insulin.max() - data.insulin[0]) / (best[1] * (272 - data.glucose[0]))
    return {
        "examples/insulin": entry(
            "examples/insulin.ipynb",
            "derived",
            {
                "I_initial": floats(first[[10, 52, 182]]),
                "objective": float((errors(best) ** 2).sum()),
                **dict(zip(["I0", "k", "gamma", "G_T"], floats(best))),
                "phi_1": float(phi_1),
                "phi_2": float(best[2] * 1e4),
            },
            "leastsq and run_solve_ivp as asked in the exercises; errors from the fourth measurement on. " + ODE,
            rtol=1e-3,
        )
    }


def kitten(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "examples/kitten", stop=24)
    k, length, tension, inertia = nb("k"), nb("L"), nb("tension"), nb("moment_of_inertia")

    def slope(t, state, system):
        theta, omega, y, r = state
        return omega, tension * r / inertia(r), r * omega, -k * omega

    results, _ = modsim.run_solve_ivp(nb("system"), slope, events=lambda t, state, system: length - list(state)[2])
    final = results.iloc[-1]
    return {
        "examples/kitten": entry(
            "examples/kitten.ipynb",
            "derived",
            {"t_end": float(results.index[-1]), **{key: float(final[key]) for key in ("theta", "omega", "r")}},
            "run_solve_ivp with the functions asked for in the exercises (the text expects about 76 s, 63 rad/s). "
            + ODE,
            rtol=5e-5,
        )
    }


def orbit(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "examples/orbit", stop=10)
    mu = nb("G") * nb("m1")
    init = modsim.State(x=nb("r_0"), y=0, vx=0, vy=-nb("v_0"))

    def slope(t, state, system):
        x, y, vx, vy = state
        a = mu / (x**2 + y**2) ** 1.5
        return vx, vy, -a * x, -a * y

    results, _ = modsim.run_solve_ivp(modsim.System(init=init, t_end=nb("t_end")), slope, rtol=1e-11)
    x, y = (float(v) / 1e9 for v in results.iloc[-1][["x", "y"]])
    return {
        "examples/orbit": entry(
            "examples/orbit.ipynb",
            "derived",
            {"x": x, "y": y, "offset": float(np.hypot(x - 147.09, y))},
            "million km; run_solve_ivp with DOP853 and rtol=1e-11. The offset is a small difference of large "
            "numbers, hence the absolute tolerance",
            rtol=1e-6,
            atol=2e-4,
        )
    }


def plague(U):
    nb = Notebook(U, "examples/plague")
    result = {}
    for name, price in (("plague", 100), ("plague_exercise", 50)):
        nb.ns["price_per_dose"] = price  # sweep_doses reads the price from the notebook namespace
        sweep = floats(nb("sweep_doses(linrange(int(budget / price_per_dose)))"))
        result[f"examples/{name}"] = entry(
            "examples/plague.ipynb",
            "executed" if price == 100 else "derived",
            {"total_infected": sweep, "objective": min(sweep), "doses": int(np.argmin(sweep))},
            "best entry of the sweep over the number of doses"
            + ("" if price == 100 else ", sweep_doses of the notebook with a price of 50"),
        )
    return result


def spiderman(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "examples/spiderman", stop=64)
    range_func, params = nb("range_func"), nb("params")
    best = modsim.maximize_scalar(range_func, params, bounds=[6, 12], options={"xatol": 1e-5})
    return {
        "examples/spiderman": entry(
            "examples/spiderman.ipynb",
            "executed",
            {
                "x_final": float(nb("x_final")),
                "sweep": [float(range_func(t, params)) for t in (3, 6, 9, 12, 15)],
                "objective": float(best.fun),
            },
            ODE,
            rtol=1e-4,
        )
    }


def throwingaxe(U):
    nb = Notebook(U, "examples/throwingaxe")
    final = nb("results").iloc[-1]
    source = "examples/throwingaxe.ipynb"
    return {
        "examples/throwingaxe": entry(source, "executed", {k: float(v) for k, v in final.items()}),
        "examples/throwingaxe_exercise": entry(
            source,
            "derived",
            {"vy": 1.5 - 2 + 9.8 / 2, "theta": -5.0},
            "closed form: 2 + vy - g/2 = 1.5; the other initial conditions are kept",
        ),
    }


def trees(U):
    first = Notebook(U, "examples/trees", stop=33)
    second = Notebook(U, "examples/trees", stop=55)
    third = Notebook(U, "examples/trees")

    def fit(nb, update):
        best = nb("best_params")
        errors = nb("error_func")(best, nb("data"), nb(update))
        return {
            "params": floats(best),
            "objective": float((errors**2).sum()),
            "mean_abs_error": float(nb("mean_abs_error(results, data)")),
        }

    return {
        "examples/trees": entry(
            "examples/trees.ipynb",
            "executed",
            {
                "model_1": {"mean_abs_error": float(first("mean_abs_error(results, data)"))},
                "model_2": fit(second, "update"),
                "model_3": fit(third, "update3"),
            },
            "least-squares fits are flat near the optimum and leastsq stops at its default tolerance",
            rtol=1e-4,
        )
    }


def wall(U):
    nb = Notebook(U, "examples/wall")
    results, flux = nb("results"), nb("Q_frame").astype(float)
    times = [86400, 172800, int(results.index[-1])]
    return {
        "examples/wall": entry(
            "examples/wall.ipynb",
            "executed",
            {
                "T_C1": floats(results.T_C1[times]),
                "T_C2": floats(results.T_C2[times]),
                "Q_in": floats(flux.Q_in[times]),
                "Q_out": floats(flux.Q_out[times]),
            },
            ODE + " Both use linear interpolation of the measured temperatures.",
            rtol=1e-4,
        )
    }


def yoyo(U):
    modsim = sys.modules["modsim"]
    nb = Notebook(U, "examples/yoyo", stop=32)
    k, inertia, mass, g, r_min = (nb(name) for name in ("k", "I", "mass", "g", "Rmin"))
    chapter = Notebook(U, "chapters/chap26")
    symbols = [chapter(name) for name in ("I", "m", "g", "r")]
    formulas = {name: chapter("soln")[chapter(name)] for name in ("a", "alpha", "T")}

    def accelerations(r):
        return {n: float(f.subs(dict(zip(symbols, (inertia, mass, g, r))))) for n, f in formulas.items()}

    def slope(t, state, system):
        theta, omega, y, v = state
        r2 = 2 * k * y + r_min**2
        total = inertia + mass * r2
        return omega, mass * g * sqrt(r2) / total, v, -mass * g * r2 / total

    start = accelerations(nb("Rmax"))
    assert np.allclose(slope(0, nb("init"), None), [0, start["alpha"], 0, start["a"]])
    results, _ = modsim.run_solve_ivp(nb("system"), slope, events=lambda t, state, system: list(state)[2])
    final = results.iloc[-1]
    return {
        "examples/yoyo": entry(
            "examples/yoyo.ipynb",
            "derived",
            {
                "t_end": float(results.index[-1]),
                "theta": float(final.theta),
                "omega": float(final.omega),
                "v": float(final.v),
                "start": start,
            },
            "start: SymPy solution of chapter 26 evaluated at Rmax; the rest: run_solve_ivp with the slope function "
            "asked for in the exercise. " + ODE,
            rtol=5e-5,
        )
    }


PARTS = [
    population_data, chap01, chap05, chap06, chap07, chap08, chap09, chap11, chap12, chap13, chap14, chap15, chap16,
    chap18, chap20, chap21, chap22, chap23, chap24, chap25, chap27, bungee1, bungee2, filter_, glucose, hiv, insulin,
    kitten, orbit, plague, spiderman, throwingaxe, trees, wall, yoyo,
]  # fmt: skip


def run(part, checkout):
    warnings.simplefilter("ignore")
    if "modsim" not in sys.modules:
        _setup.use(checkout)
    with contextlib.redirect_stdout(io.StringIO()):
        return part(checkout)


if __name__ == "__main__":
    checkout = str(Path(sys.argv[1]).resolve())
    wanted = [p for p in PARTS if len(sys.argv) == 2 or p.__name__.strip("_") in sys.argv[2:]]
    path = ROOT / "oracle/expected.json"
    expected = json.loads(path.read_text()) if path.exists() else {}
    with ProcessPoolExecutor(4) as pool:
        jobs = {part.__name__: pool.submit(run, part, checkout) for part in wanted}
        for name, job in jobs.items():
            try:
                expected.update({f"models/{key}.py": value for key, value in job.result().items()})
            except Exception as error:  # noqa: BLE001
                print(name, type(error).__name__, error)
    path.write_text(json.dumps(dict(sorted(expected.items())), indent=2) + "\n")
