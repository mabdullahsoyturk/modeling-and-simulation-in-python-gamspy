"""Baseball without air resistance, and in the thinner air of Denver, exercises 1 and 2 (chapters/chap22.ipynb)."""

from _baseball import range_of


def solve():
    return {"no_drag": range_of(C_d=0), "denver": range_of(rho=1.0)}


if __name__ == "__main__":
    print(solve())
