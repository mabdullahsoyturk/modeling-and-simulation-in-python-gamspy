"""Read the data files used by the chapter models."""

import csv
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent.parent / "data"


def world_population(column="census"):
    """Population estimates 1950-2016 in billions, as (year, value) records."""
    with open(DATA / "world_population.csv") as file:
        return [(row["year"], float(row[column]) / 1e9) for row in csv.DictReader(file) if row[column]]


def glucose_insulin():
    """Glucose (mg/dL) and insulin (microU/mL) measurements by time (min)."""
    with open(DATA / "glucose_insulin.csv") as file:
        rows = list(csv.DictReader(file))
    return [int(r["time"]) for r in rows], [float(r["glucose"]) for r in rows], [float(r["insulin"]) for r in rows]
