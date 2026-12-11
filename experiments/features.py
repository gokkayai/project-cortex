"""Compare identical, nested channel subsets across four models."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import RESULTS, load
from src.evaluation import SEED, development, evaluate
from src.sensitivity import study_models


def run():
    X, y = load()
    train, test = development(len(y))
    # A monotone rank association detects marginal shifts in channel amplitude.
    ranked = X.iloc[train].rank().corrwith(y.iloc[train]).abs().sort_values(ascending=False)
    orders = {"ranked": ranked.index}
    for seed in [SEED, SEED + 1, SEED + 2]:
        orders[f"random_{seed}"] = np.random.default_rng(seed).permutation(X.columns)
    rows = []
    for k in [2, 4, 8, 14]:
        for label, order in orders.items():
            if k == 14 and label != "ranked":
                continue  # all orders have the same complete set
            columns = list(order[:k]) if k < 14 else list(X.columns)
            for name, model in study_models(k).items():
                stats = evaluate(model, X[columns], y, train, test)
                rows.append(dict(model=name, k=k, subset=label if k < 14 else "all",
                                 channels=" ".join(columns), **stats))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "features.csv", index=False)
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(8.5, 6), layout="constrained")
    for (name, group), ax in zip(table.groupby("model"), axes.flat):
        for label in orders:
            series = group[group.subset.isin([label, "all"])]
            ax.plot(series.k, series.balanced_accuracy, marker=".", label=label)
        ax.axhline(.5, linestyle=":", color="gray")
        ax.set(title=name, xticks=[2, 4, 8, 14])
    fig.supxlabel("Number of channels")
    fig.supylabel("Development balanced accuracy")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(RESULTS / "features.png", dpi=140)
    plt.close(fig)
    return table


if __name__ == "__main__":
    print(run().groupby(["model", "k"]).balanced_accuracy.agg(["min", "max"]).round(3))
