"""Read the data files used by the case studies."""

import csv
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent.parent / "data"


def glucose_insulin():
    """Measurement times (min), glucose (mg/dL) and insulin (microU/mL)."""
    with open(DATA / "glucose_insulin.csv") as file:
        rows = list(csv.DictReader(file))
    return [int(r["time"]) for r in rows], [float(r["glucose"]) for r in rows], [float(r["insulin"]) for r in rows]
