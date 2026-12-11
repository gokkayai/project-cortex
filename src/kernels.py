"""Small, fixed candidate grids; ties retain the first candidate."""
from itertools import product

import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC

from src.evaluation import model_pipeline

KERNELS = {"Polynomial": "poly", "RBF": "rbf"}


def candidates(kernel, n_features):
    degrees = [2, 3] if kernel == "poly" else [3]  # unused by RBF
    for cost, width, degree in product([1, 4], [.25, 1], degrees):
        yield dict(C=cost, gamma=width/n_features, degree=degree)


def kernel_model(kernel, **params):
    return model_pipeline(SVC(kernel=kernel, coef0=1, **params))


def select_kernel(kernel, X, y, inner_train, validation):
    if set(y.iloc[inner_train]) != {0, 1} or set(y.iloc[validation]) != {0, 1}:
        raise ValueError("Both classes are needed in inner training and validation.")
    if set(inner_train).intersection(validation):
        raise ValueError("Inner train and validation overlap.")
    scores = []
    for params in candidates(kernel, X.shape[1]):
        model = kernel_model(kernel, **params)
        model.fit(X.iloc[inner_train], y.iloc[inner_train])
        pred = model.predict(X.iloc[validation])
        score = balanced_accuracy_score(y.iloc[validation], pred)
        scores.append(dict(**params, validation_ba=score))
    best = max(scores, key=lambda row: row["validation_ba"])
    settings = {key: best[key] for key in ("C", "gamma", "degree")}
    return settings, pd.DataFrame(scores)
