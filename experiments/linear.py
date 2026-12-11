"""Fit baselines on the first 60% and evaluate on the next 20%."""
import pandas as pd

from src.data import RESULTS, load
from src.evaluation import development, evaluate, linear_models


def run():
    X, y = load()
    train, test = development(len(y))
    rows = [dict(model=name, **evaluate(model, X, y, train, test))
            for name, model in linear_models().items()]
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "linear.csv", index=False)
    return table


if __name__ == "__main__":
    print(run().round(4).to_string(index=False))
