"""Analytic rate of the milk, and milk kept in a refrigerator, exercises 1 and 2 (chapters/chap16.ipynb).

A refrigerator keeps the temperature of the milk constant, which is the model of the chapter with a rate of 0.
"""

from chap16_adding_milk import analytic_rate, best_mixing_time


def solve():
    return {**best_mixing_time(r_coffee=0.0115, r_milk=0), "r_milk": analytic_rate(T_init=5, T_final=20, t_end=15)}


if __name__ == "__main__":
    print(solve())
