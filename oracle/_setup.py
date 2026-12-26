"""Import modsim.py from the upstream checkout, with tight tolerances as defaults.

The upstream functions are used as they are. Only defaults that the caller may override are changed:
run_solve_ivp passes rtol=1e-3 (the SciPy default) and root_scalar rtol=1e-4, which is less accurate
than the discretised GAMSPy models, so the reference runs use tighter values.
"""

import os
import sys

os.environ["MPLBACKEND"] = "Agg"


def use(checkout, tight=True):
    sys.path.insert(0, str(checkout))
    os.chdir(os.path.join(checkout, "data"))
    import modsim
    import pandas as pd

    pd.options.mode.copy_on_write = True
    modsim.animate = lambda *args, **kwargs: None
    modsim.show = lambda *args, **kwargs: None
    if tight:
        for name, options in {
            "run_solve_ivp": {"method": "DOP853", "rtol": 1e-9, "atol": 1e-12},
            "root_scalar": {"rtol": 1e-13, "xtol": 1e-13},
            "maximize_scalar": {"options": {"xatol": 1e-9}},
        }.items():
            setattr(modsim, name, _with_defaults(getattr(modsim, name), options))
    return modsim


def _with_defaults(function, defaults):
    def wrapped(*args, **kwargs):
        return function(*args, **{**defaults, **kwargs})

    wrapped.__name__ = function.__name__
    return wrapped
