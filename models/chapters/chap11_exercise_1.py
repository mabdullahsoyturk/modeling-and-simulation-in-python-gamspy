"""SIR model with 4 days between contacts and 5 days to recover, exercise 1 (chapters/chap11.ipynb)."""

import chap11_sir


def solve():
    return chap11_sir.solve(contact_time=4, recovery_time=5)


if __name__ == "__main__":
    print(solve())
