# Modeling and Simulation in Python in GAMSPy

GAMSPy translations of the models in *Modeling and Simulation in Python* by Allen B. Downey: population growth,
epidemics, cooling, pharmacokinetics, falling, flying and rotating objects, and the case studies of the book.

Translated from the code of [AllenDowney/ModSimPy](https://github.com/AllenDowney/ModSimPy) at commit
`9ee7790f3da3f1284c5e1e1262a05692f9843084`. This is an independent adaptation, not affiliated with the author.
Only code was ported; the text of the book is not reproduced here.
The book can be read at <https://allendowney.github.io/ModSimPy/>.

## How simulations become models

- Difference equations are equations over an ordered set of time steps, linked with `lead`, with the same step
  as in the book. All steps are solved at once.
- Differential equations are discretised with the trapezoidal rule (`hiv_model` uses the Hermite-Simpson scheme).
  Every docstring states the number of steps.
- Event times are found by making the step a free variable and fixing the state at the end.
- Root finding frees a parameter and fixes a final value. Such square systems are solved as CNS.
- Parameter sweeps are one equation system indexed by the parameter.
- Parameter fits and maximisations are NLP, MIP or MINLP models with the simulation as constraints.

## Usage

```sh
uv sync
uv run gamspy install solver scip --use-uv
uv run python models/examples/spiderman.py   # run one model
uv run pytest -n auto                        # compare every model with its reference value
```

CONOPT and CPLEX come with GAMSPy; the second command adds SCIP. Many models have a few thousand variables and need a
full or academic GAMSPy license.

## How the translations are checked

Each model defines `solve()`, which returns its results. The tests compare them with `oracle/expected.json`:

- *executed*: value computed by the code of the upstream notebook with the upstream `modsim.py`,
- *derived*: closed form, or a solution of an exercise written with the functions of the notebook and `modsim.py`
  (the public notebooks do not contain solutions).

The file is regenerated with

```sh
uv run --group oracle python oracle/run_reference.py <checkout of AllenDowney/ModSimPy>
```

`run_solve_ivp` uses the loose default tolerance of SciPy (1e-3). The reference runs pass `DOP853` with `rtol=1e-9`
and tighter tolerances for the root finding and optimisation functions, so that the comparison measures the
error of the translation. Difference equations agree to 1e-6. Discretised differential equations are compared with a
relative tolerance of 1e-4 or less, fitted parameters with 1e-3; the notes in `expected.json` give
the reasons.

## Observations on the upstream code

- `bungee2.ipynb`: the formula for the acceleration by the falling cord expects the position relative to the
  attachment point, but the slope function passes the height above ground. The translation keeps this.
- `glucose.ipynb`: the result of `leastsq` depends on its finite-difference step and on the starting guess. The
  reference uses `epsfcn=1e-8` and reaches the optimum that GAMSPy finds (sum of squares 325.59); with the default
  step and tight ODE tolerances it stopped at 360.5.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [chapters/chap01_exercises_5_6](models/chapters/chap01_exercises_5_6.py) | Falling penny with a terminal velocity of 29 m/s, exercises 5 and 6 (chapters/chap01.ipynb). | `chapters/chap01.ipynb` | derived |
| [chapters/chap01_falling_penny](models/chapters/chap01_falling_penny.py) | Penny dropped from the Empire State Building without air resistance (chapters/chap01.ipynb). | `chapters/chap01.ipynb` | executed |
| [chapters/chap05_exercise_1](models/chapters/chap05_exercise_1.py) | Constant growth estimated from the data since 1970, exercise 1 (chapters/chap05.ipynb). | `chapters/chap05.ipynb` | derived |
| [chapters/chap05_linear_growth](models/chapters/chap05_linear_growth.py) | World population with constant annual growth (chapters/chap05.ipynb). | `chapters/chap05.ipynb` | executed |
| [chapters/chap06_exercise_1](models/chapters/chap06_exercise_1.py) | Growth rates before and after 1980 fitted to the census estimates, exercise 1 (chapters/chap06.ipynb). | `chapters/chap06.ipynb` | derived |
| [chapters/chap06_proportional_growth](models/chapters/chap06_proportional_growth.py) | World population with constant birth and death rates (chapters/chap06.ipynb). | `chapters/chap06.ipynb` | executed |
| [chapters/chap07_exercises](models/chapters/chap07_exercises.py) | Quadratic growth written with r and K, for 25 initial populations, exercises 1 and 2 (chapters/chap07.ipynb). | `chapters/chap07.ipynb` | derived |
| [chapters/chap07_quadratic_growth](models/chapters/chap07_quadratic_growth.py) | World population with quadratic (logistic) growth and its equilibrium (chapters/chap07.ipynb). | `chapters/chap07.ipynb` | executed |
| [chapters/chap08_exercise_1](models/chapters/chap08_exercise_1.py) | Projection with a linearly declining growth rate, exercise 1 (chapters/chap08.ipynb). | `chapters/chap08.ipynb` | derived |
| [chapters/chap08_projection](models/chapters/chap08_projection.py) | Projection of the world population to 2100 with the quadratic model (chapters/chap08.ipynb). | `chapters/chap08.ipynb` | executed |
| [chapters/chap09_logistic_growth](models/chapters/chap09_logistic_growth.py) | Logistic differential equation, solved by discretisation (chapters/chap09.ipynb). | `chapters/chap09.ipynb` | executed |
| [chapters/chap11_exercise_1](models/chapters/chap11_exercise_1.py) | SIR model with 4 days between contacts and 5 days to recover, exercise 1 (chapters/chap11.ipynb). | `chapters/chap11.ipynb` | derived |
| [chapters/chap11_sir](models/chapters/chap11_sir.py) | SIR model of an epidemic in a class of 90 students (chapters/chap11.ipynb). | `chapters/chap11.ipynb` | executed |
| [chapters/chap12_vaccination](models/chapters/chap12_vaccination.py) | Effect of immunisation before the epidemic, for 21 immunised fractions (chapters/chap12.ipynb). | `chapters/chap12.ipynb` | executed |
| [chapters/chap13_exercise_1](models/chapters/chap13_exercise_1.py) | Contact rate that infects 40% of the class, exercise 1 (chapters/chap13.ipynb). | `chapters/chap13.ipynb` | derived |
| [chapters/chap13_sweep_beta_gamma](models/chapters/chap13_sweep_beta_gamma.py) | Total infections for 11 contact rates and 4 recovery rates (chapters/chap13.ipynb). | `chapters/chap13.ipynb` | executed |
| [chapters/chap14_contact_number](models/chapters/chap14_contact_number.py) | Total infections as a function of the contact number beta / gamma (chapters/chap14.ipynb). | `chapters/chap14.ipynb` | executed |
| [chapters/chap14_exercises_2_3](models/chapters/chap14_exercises_2_3.py) | Contact number from a survey, and peak of the epidemic, exercises 2 and 3 (chapters/chap14.ipynb). | `chapters/chap14.ipynb` | derived |
| [chapters/chap15_coffee_cooling](models/chapters/chap15_coffee_cooling.py) | Newton's law of cooling, and the rate that explains a measurement (chapters/chap15.ipynb). | `chapters/chap15.ipynb` | executed |
| [chapters/chap15_exercises](models/chapters/chap15_exercises.py) | Milk that warms up to 20 degrees in 15 minutes, exercises 1 and 2 (chapters/chap15.ipynb). | `chapters/chap15.ipynb` | derived |
| [chapters/chap15_root_finding](models/chapters/chap15_root_finding.py) | Roots of a cubic in given brackets (chapters/chap15.ipynb). | `chapters/chap15.ipynb` | executed |
| [chapters/chap16_adding_milk](models/chapters/chap16_adding_milk.py) | When to add the milk to the coffee (chapters/chap16.ipynb). | `chapters/chap16.ipynb` | executed |
| [chapters/chap16_exercises](models/chapters/chap16_exercises.py) | Analytic rate of the milk, and milk kept in a refrigerator, exercises 1 and 2 (chapters/chap16.ipynb). | `chapters/chap16.ipynb` | derived |
| [chapters/chap18_exercise_1](models/chapters/chap18_exercise_1.py) | Glucose minimal model with a step of 1 min instead of 2 min, exercise 1 (chapters/chap18.ipynb). | `chapters/chap18.ipynb` | derived |
| [chapters/chap18_glucose_minimal_model](models/chapters/chap18_glucose_minimal_model.py) | Glucose minimal model with given parameters (chapters/chap18.ipynb). | `chapters/chap18.ipynb` | executed |
| [chapters/chap20_dropping_pennies](models/chapters/chap20_dropping_pennies.py) | Penny dropped without air resistance, as a differential equation (chapters/chap20.ipynb). | `chapters/chap20.ipynb` | executed |
| [chapters/chap20_exercise_1](models/chapters/chap20_exercise_1.py) | Time for a stopped Earth to fall into the Sun, exercise 1 (chapters/chap20.ipynb). | `chapters/chap20.ipynb` | derived |
| [chapters/chap21_exercises](models/chapters/chap21_exercises.py) | Penny thrown down faster than its terminal velocity, and drag of a quarter, exercises 1 and 2 (chap21.ipynb). | `chapters/chap21.ipynb` | derived |
| [chapters/chap21_penny_drag](models/chapters/chap21_penny_drag.py) | Penny dropped from the Empire State Building with air resistance (chapters/chap21.ipynb). | `chapters/chap21.ipynb` | executed |
| [chapters/chap22_baseball](models/chapters/chap22_baseball.py) | Flight of a baseball with air resistance (chapters/chap22.ipynb). | `chapters/chap22.ipynb` | executed |
| [chapters/chap22_exercise_3](models/chapters/chap22_exercise_3.py) | Baseball with a coefficient of drag that depends on the speed, exercise 3 (chapters/chap22.ipynb). | `chapters/chap22.ipynb` | derived |
| [chapters/chap22_exercises_1_2](models/chapters/chap22_exercises_1_2.py) | Baseball without air resistance, and in the thinner air of Denver, exercises 1 and 2 (chapters/chap22.ipynb). | `chapters/chap22.ipynb` | derived |
| [chapters/chap23_exercise_1](models/chapters/chap23_exercise_1.py) | Minimum speed of a home run in Fenway Park, exercise 1 (chapters/chap23.ipynb). | `chapters/chap23.ipynb` | derived |
| [chapters/chap23_optimal_range](models/chapters/chap23_optimal_range.py) | Launch angle that maximises the range of a baseball (chapters/chap23.ipynb). | `chapters/chap23.ipynb` | executed |
| [chapters/chap24_exercise_1](models/chapters/chap24_exercise_1.py) | Rolling the paper at constant linear velocity, exercise 1 (chapters/chap24.ipynb). | `chapters/chap24.ipynb` | derived |
| [chapters/chap24_toilet_paper](models/chapters/chap24_toilet_paper.py) | Rolling 47 m of toilet paper at constant angular velocity (chapters/chap24.ipynb). | `chapters/chap24.ipynb` | executed |
| [chapters/chap25_exercise_1](models/chapters/chap25_exercise_1.py) | Force of a second push that brings the teapot to the target, exercise 1 (chapters/chap25.ipynb). | `chapters/chap25.ipynb` | derived |
| [chapters/chap25_turntable](models/chapters/chap25_turntable.py) | Teapot on a turntable: push, coast and stop, and the friction (chapters/chap25.ipynb). | `chapters/chap25.ipynb` | executed |
| [chapters/chap27_under_the_hood](models/chapters/chap27_under_the_hood.py) | The differential equation dy/dt = y sin(t), y(0) = 1 (chapters/chap27.ipynb). | `chapters/chap27.ipynb` | executed |
| [examples/bungee1](models/examples/bungee1.py) | Bungee jump from 80 m with a cord modelled as a spring (examples/bungee1.ipynb). | `examples/bungee1.ipynb` | executed |
| [examples/bungee1_exercise](models/examples/bungee1_exercise.py) | Cord length for a bungee dunk, i.e. a lowest point at height 0, exercise (examples/bungee1.ipynb). | `examples/bungee1.ipynb` | derived |
| [examples/bungee2](models/examples/bungee2.py) | Bungee jump that includes the mass of the cord (examples/bungee2.ipynb). | `examples/bungee2.ipynb` | executed |
| [examples/filter](models/examples/filter.py) | Low-pass filter: output ratio and phase offset for 9 frequencies (examples/filter.ipynb). | `examples/filter.ipynb` | derived |
| [examples/glucose](models/examples/glucose.py) | Glucose minimal model fitted to measurements (examples/glucose.ipynb). | `examples/glucose.ipynb` | executed |
| [examples/glucose_exercise](models/examples/glucose_exercise.py) | Sensitivity of the glucose fit to the starting guess, exercise (examples/glucose.ipynb). | `examples/glucose.ipynb` | derived |
| [examples/hiv_model](models/examples/hiv_model.py) | HIV concentration during acute infection, model of Phillips (1996) (examples/hiv_model.ipynb). | `examples/hiv_model.ipynb` | derived |
| [examples/insulin](models/examples/insulin.py) | Insulin minimal model, simulated and fitted to measurements (examples/insulin.ipynb). | `examples/insulin.ipynb` | derived |
| [examples/kitten](models/examples/kitten.py) | Kitten that unrolls 47 m of toilet paper with a constant force (examples/kitten.ipynb). | `examples/kitten.ipynb` | derived |
| [examples/orbit](models/examples/orbit.py) | Orbit of the Earth around the Sun for one year (examples/orbit.ipynb). | `examples/orbit.ipynb` | derived |
| [examples/plague](models/examples/plague.py) | Splitting a budget between vaccination and hand washing (examples/plague.ipynb). | `examples/plague.ipynb` | executed |
| [examples/plague_exercise](models/examples/plague_exercise.py) | Vaccination and hand washing when a dose costs 50 dollars, exercise (examples/plague.ipynb). | `examples/plague.ipynb` | derived |
| [examples/spiderman](models/examples/spiderman.py) | Spider-Man swings from the Empire State Building and lets go (examples/spiderman.ipynb). | `examples/spiderman.ipynb` | executed |
| [examples/throwingaxe](models/examples/throwingaxe.py) | Flight of a thrown axe (examples/throwingaxe.ipynb). | `examples/throwingaxe.ipynb` | executed |
| [examples/throwingaxe_exercise](models/examples/throwingaxe_exercise.py) | Initial vertical speed for a final height of 1.5 m, exercise (examples/throwingaxe.ipynb). | `examples/throwingaxe.ipynb` | derived |
| [examples/trees](models/examples/trees.py) | Growth curves of Douglas fir with a fractal dimension (examples/trees.ipynb). | `examples/trees.ipynb` | executed |
| [examples/wall](models/examples/wall.py) | Heat flow through a wall with two thermal masses (examples/wall.ipynb). | `examples/wall.ipynb` | executed |
| [examples/yoyo](models/examples/yoyo.py) | Descent of a yo-yo (examples/yoyo.ipynb and chapters/chap26.ipynb). | `examples/yoyo.ipynb` | derived |

## Not translated

- Chapters 2, 3 and 4 (bike share): random-walk simulations and introduction to Python functions and loops.
- Chapter 1, exercises 1-4, 7 and 8: Python syntax, unit conversion and an open question.
- Chapter 10: introduces case studies. Its trees case study is `examples/trees`; the historical population data are
  only plotted, and the exercise to find a model for them has no defined solution.
- Chapter 12, exercise 1 (quarantine): open question without data.
- Chapter 14, exercise 1: a plot of the results of the chapter against `beta - gamma`.
- Chapter 17: interpolation and plots of the glucose data, used as input in chapter 18.
- Chapter 19: introduces case studies, which are in `examples`.
- Chapter 26: introduces case studies; its yo-yo equations are part of `examples/yoyo`.
- `examples/queue`, `examples/salmon`: random simulations.
- `examples/population`: a download and plot of data. `examples/header`: a template.
- `examples/filter`: the transient simulations and the open exercise on other filters. The translation computes the
  periodic steady state, from which output ratio and phase offset follow.
- `examples/glucose`: the third starting guess tried for the exercise leads `leastsq` to a poor local optimum; it is
  not compared.
- `examples/hiv_model`, `examples/orbit`: discussion questions, and experiments with the tolerances of the ODE solver.
- `examples/trees`: the open exercise on an analytic solution.
- Plots, animations and the comparison of solver internals in chapter 27.

## Data

`data/glucose_insulin.csv` (measurements of Pacini and Bergman, 1986), `data/baseball_drag.csv` (digitised by Downey
from Adair, *The Physics of Baseball*) and `data/DataOWall.csv` are copies of the upstream files. The wall data belong
to Gori, Marincioni, Biddulph and Elwell, *Energy and Buildings* 135 (2017) 398-409,
<https://doi.org/10.1016/j.enbuild.2016.10.043>, published under CC BY 4.0. `data/world_population.csv` and `data/population_projections.csv`
contain the US Census and UN columns of the archived Wikipedia page "World population estimates" in the upstream
repository.

## License

MIT, as the code of ModSimPy. The copyright notice of Allen Downey is kept in [LICENSE](LICENSE). The models were
rewritten for GAMSPy. The text of the book and the notebooks is under CC BY-NC-SA 4.0 and is not part of this repository.
