"""Contact number from a survey, and peak of the epidemic, exercises 2 and 3 (chapters/chap14.ipynb).

Exercise 2: 26% of the students were infected. Exercise 3: largest fraction infected at the same time for
the sweep of the chapter.
"""

from _sir import sweep
from chap14_contact_number import contact_numbers


def solve():
    _, peak = sweep(betas=[0.1 * k for k in range(1, 12)], gammas=[0.2, 0.4, 0.6, 0.8])
    return {"contact_number": contact_numbers([1 - 0.26])[0], "peak_infected": peak}


if __name__ == "__main__":
    print(solve())
