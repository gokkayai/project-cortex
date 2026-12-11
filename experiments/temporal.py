"""Final within-recording comparison with separately nested model selection."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

from src.data import RESULTS, load
from src.evaluation import SEED, evaluate, linear_models
from src.kernels import KERNELS, kernel_model, select_kernel


def partitions(y):
    rows = np.arange(len(y))
    cut = 4 * len(y) // 5
    train, test = train_test_split(rows, test_size=len(y)-cut, stratify=y, random_state=SEED)
    yield "Random", np.sort(train), np.sort(test), 0
    yield "Chronological", rows[:cut], rows[cut:], 0
    for gap in [128, 640]:
        yield f"Gap {gap}", rows[:cut-gap], rows[cut:], gap
        yield f"Control {gap}", rows[gap:cut], rows[cut:], 0


def proximity(train, test, y):
    """Match by acquisition index alone; choose the earlier row on a tie."""
    pos = np.searchsorted(train, test)
    left = train[np.maximum(pos-1, 0)]
    right = train[np.minimum(pos, len(train)-1)]
    nearest = np.where(abs(test-left) <= abs(test-right), left, right)
    distance = abs(test-nearest)
    return dict(median_distance=np.median(distance), adjacent_share=np.mean(distance==1),
                time_only_ba=balanced_accuracy_score(y.iloc[test], y.iloc[nearest]))


def run():
    X, y = load()
    rows, searches, audits = [], [], []
    for protocol, train, test, gap in partitions(y):
        if protocol == "Random":
            fit, valid = train_test_split(train, test_size=.5, stratify=y.iloc[train],
                                          random_state=SEED)
        else:
            assert train[-1] + gap < test[0]
            cut = len(train)//2
            fit, valid = train[:cut-gap], train[cut:]
            assert fit[-1] + gap < valid[0]
        audit = dict(protocol=protocol, n_train=len(train), n_test=len(test), gap=gap,
                     n_inner_fit=len(fit), inner_fit_closed=int(y.iloc[fit].sum()),
                     n_validation=len(valid), validation_closed=int(y.iloc[valid].sum()),
                     test_closed=int(y.iloc[test].sum()), **proximity(train, test, y))
        audits.append(audit)
        models = linear_models()
        for name, kernel in KERNELS.items():
            settings, scores = select_kernel(kernel, X, y, fit, valid)
            models[name] = kernel_model(kernel, **settings)
            selected = scores.validation_ba.idxmax()
            scores["selected"] = scores.index == selected
            searches.append(scores.assign(protocol=protocol, model=name))
        for name, model in models.items():
            rows.append(dict(protocol=protocol, model=name, **evaluate(model, X, y, train, test)))
        print(f"Finished {protocol}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "temporal.csv", index=False)
    pd.DataFrame(audits).to_csv(RESULTS / "split_audit.csv", index=False)
    pd.concat(searches).to_csv(RESULTS / "temporal_search.csv", index=False)
    pivot = table.pivot(index="model", columns="protocol", values="balanced_accuracy")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    pivot[["Random", "Chronological"]].plot.barh(ax=axes[0])
    pivot[["Gap 128", "Control 128", "Gap 640", "Control 640"]].plot.barh(ax=axes[1])
    for ax, title in zip(axes, ["Random vs chronological test", "Equal-size histories, fixed final test"]):
        ax.axvline(.5, linestyle=":", color="black")
        ax.set(xlim=(0, 1), xlabel="Balanced accuracy", ylabel="", title=title)
        ax.legend(fontsize=8, loc="lower right")
    fig.savefig(RESULTS / "temporal.png", dpi=140)
    plt.close(fig)
    return pivot


if __name__ == "__main__":
    print(run().round(4))
