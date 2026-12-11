"""Common estimators, chronological development split and timing conventions."""
from time import perf_counter

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SEED = 42


class QuantileClipper(TransformerMixin, BaseEstimator):
    """Learn a central amplitude interval for each channel from fit rows only."""

    def fit(self, X, y=None):
        self.lower_, self.upper_ = np.quantile(X, [.005, .995], axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X), self.lower_, self.upper_)


def model_pipeline(estimator):
    return make_pipeline(QuantileClipper(), StandardScaler(), estimator)


def linear_models():
    return {
        "Majority": DummyClassifier(strategy="most_frequent"),
        "Logistic": model_pipeline(LogisticRegression(C=1, max_iter=500)),
        "Linear SVM": model_pipeline(LinearSVC(C=1, dual=False, random_state=SEED)),
    }


def development(n):
    rows = np.arange(n)
    return rows[:3*n//5], rows[3*n//5:4*n//5]


def evaluate(model, X, y, train, test):
    if np.intersect1d(train, test).size:
        raise ValueError("Training and evaluation indices overlap.")
    X_train, X_test = X.iloc[train], X.iloc[test]
    y_train, y_test = y.iloc[train], y.iloc[test]
    if min(y_test.value_counts().reindex([0, 1], fill_value=0)) == 0:
        raise ValueError("Evaluation block lacks a class.")
    start = perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = perf_counter() - start
    durations = []
    for _ in range(3):
        start = perf_counter()
        predictions = model.predict(X_test)
        durations.append(perf_counter() - start)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    return dict(n_train=len(train), n_test=len(test), train_closed=int(y_train.sum()),
                test_closed=int(y_test.sum()), accuracy=accuracy_score(y_test, predictions),
                balanced_accuracy=balanced_accuracy_score(y_test, predictions),
                macro_f1=f1_score(y_test, predictions, average="macro"),
                tn=tn, fp=fp, fn=fn, tp=tp, fit_s=fit_seconds,
                predict_s=np.median(durations))
