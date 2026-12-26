"""Execute the code cells of an upstream ModSimPy notebook and return its namespace."""

import json
import re
from pathlib import Path

SKIP = re.compile(r"^\s*%|urlretrieve|requests\.get", re.M)


class Notebook:
    """Runs cells of a student notebook in order.

    Student notebooks contain empty exercise cells, and later cells may use names that only exist once
    the exercise is solved. `solutions` maps a cell number to code that is run in place of that cell.
    Cells that fail are recorded in `failed` instead of stopping the run.
    """

    def __init__(self, checkout, name, solutions=None, stop=None, skip=()):
        import matplotlib.pyplot as plt

        self.ns = {"__name__": name}
        self.failed = {}
        cells = json.loads((Path(checkout) / f"{name}.ipynb").read_text())["cells"]
        exec("from modsim import *", self.ns)
        for i, cell in enumerate(cells):
            if stop is not None and i >= stop:
                break
            source = (solutions or {}).get(i, "".join(cell["source"]))
            if cell["cell_type"] != "code" or i in skip or SKIP.search(source):
                continue
            source = re.sub(r"^(\s*)!.*$", r"\1pass", source, flags=re.M)
            source = re.sub(r"^\s*download\((.|\n)*?\)\s*$", "", source, flags=re.M)
            try:
                exec(compile(source, f"{name}[{i}]", "exec"), self.ns)
            except Exception as error:  # noqa: BLE001
                self.failed[i] = f"{type(error).__name__}: {error}"
            plt.close("all")

    def __getitem__(self, key):
        return self.ns[key]

    def __call__(self, expression):
        return eval(expression, self.ns)
