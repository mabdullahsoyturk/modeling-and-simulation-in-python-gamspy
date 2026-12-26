"""Force of a second push that brings the teapot to the target, exercise 1 (chapters/chap25.ipynb).

With the friction estimated in the chapter, the table has to turn by the remaining angle pi - 1.5.
"""

import math

from chap25_turntable import turn


def solve():
    friction = turn(force=2, theta_final=1.5)["friction"]
    return turn(friction=friction, theta_final=math.pi - 1.5)


if __name__ == "__main__":
    print(solve())
