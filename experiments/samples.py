"""Measure learning curves on nested chronological prefixes and one fixed block."""
import matplotlib.pyplot as plt
import pandas as pd

from src.data import RESULTS, load
from src.evaluation import development, evaluate
from src.sensitivity import study_models


def run():
    X, y = load()
    train, test = development(len(y))
    rows = []
    for fraction in [.10, .25, .50, .75, 1.0]:
        prefix = train[:round(fraction * len(train))]
        for name, model in study_models(X.shape[1]).items():
            stats = evaluate(model, X, y, prefix, test)
            rows.append(dict(fraction=fraction, model=name, **stats))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "samples.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    metrics = ["balanced_accuracy", "fit_s", "predict_s"]
    for ax, metric, title in zip(axes, metrics, ["Balanced accuracy", "Fit time (s)", "Batch prediction (s)"]):
        for name, group in table.groupby("model"):
            ax.plot(group.fraction * 100, group[metric], marker=".", label=name)
        ax.set(xlabel="Training prefix (%)", ylabel=title, xticks=[10, 25, 50, 75, 100])
        if metric.endswith("_s"):
            ax.set_yscale("log")
    axes[0].axhline(.5, linestyle=":", color="gray")
    axes[0].legend(fontsize=8)
    fig.savefig(RESULTS / "samples.png", dpi=140)
    plt.close(fig)
    return table


if __name__ == "__main__":
    print(run()[["fraction", "model", "balanced_accuracy", "fit_s", "predict_s"]].round(4))
