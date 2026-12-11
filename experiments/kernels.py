"""Tune kernels inside the first training block, then refit and assess."""
import matplotlib.pyplot as plt
import pandas as pd

from src.data import RESULTS, load
from src.evaluation import development, evaluate
from src.kernels import KERNELS, kernel_model, select_kernel


def run():
    X, y = load()
    train, test = development(len(y))
    middle = len(train)//2
    rows, searches = [], []
    for name, kernel in KERNELS.items():
        settings, scores = select_kernel(kernel, X, y, train[:middle], train[middle:])
        searches.append(scores.assign(model=name))
        measured = evaluate(kernel_model(kernel, **settings), X, y, train, test)
        rows.append(dict(model=name, **settings, **measured))
    pd.concat(searches).to_csv(RESULTS / "kernel_search.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "kernels.csv", index=False)
    comparison = pd.concat([pd.read_csv(RESULTS / "linear.csv"), table])
    ax = comparison.plot.barh(x="model", y="balanced_accuracy", legend=False, xlim=(0, 1))
    ax.axvline(.5, linestyle="--", color="gray")
    ax.set(xlabel="Balanced accuracy", ylabel="", title="Chronological development assessment")
    ax.figure.tight_layout()
    ax.figure.savefig(RESULTS / "development.png", dpi=140)
    plt.close(ax.figure)
    return table


if __name__ == "__main__":
    print(run().round(4).to_string(index=False))
