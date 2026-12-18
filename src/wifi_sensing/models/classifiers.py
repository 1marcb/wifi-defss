"""Step 1.33 -- baseline classifiers (Section 11.5, 10.3.3)."""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_svm(C: float = 10.0, gamma: str | float = "scale"):
    """RBF support vector machine on standardised features."""
    return make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma))


def make_random_forest(n_estimators: int = 300, seed: int = 0):
    return RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=-1)


def make_majority():
    """Baseline worth beating #1: always predict the most frequent class."""
    return DummyClassifier(strategy="most_frequent")


MODELS = {"SVM (RBF)": make_svm, "Random forest": make_random_forest, "Majority class": make_majority}
