"""Step 1.34 -- honest evaluation (Sections 10.3-10.4, Table 11.2).

Define splits by RECORDING, never by frame. Adjacent windows of one recording
share noise realisation, clothing, furniture and pose; a random split over
frames lets the model memorise the recording. Include that leaky split anyway,
labelled as such: the gap between it and the cross-domain splits is the finding.

Report mean +/- std over folds, macro F1, the worst class, and the confusion matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut

# (row label, group key, splitter kind) -- Table 11.2
SPLITS = [
    ("Random over frames (leaky)", None, "kfold"),
    ("Leave-one-session-out", "session", "groupkfold"),
    ("Leave-one-user-out", "user", "logo"),
    ("Leave-one-room-out", "room", "logo"),
    ("Leave-one-orientation-out", "orientation", "logo"),
]


def split_indices(kind: str, n: int, groups: np.ndarray | None = None, n_splits: int = 5, seed: int = 0):
    idx = np.arange(n)
    if kind == "kfold":
        return list(KFold(n_splits, shuffle=True, random_state=seed).split(idx))
    if kind == "groupkfold":
        k = min(n_splits, len(np.unique(groups)))
        return list(GroupKFold(k).split(idx, groups=groups))
    if kind == "logo":
        return list(LeaveOneGroupOut().split(idx, groups=groups))
    raise ValueError(kind)


@dataclass
class SplitResult:
    name: str
    acc_mean: float
    acc_std: float
    f1_mean: float
    f1_std: float
    worst_class: str
    worst_recall: float
    n_folds: int
    confusion: np.ndarray


def evaluate(model_factory, X, y, folds, class_names, name: str = "") -> SplitResult:
    """Train/test on each fold; aggregate accuracy, macro F1, per-class recall, confusion."""
    labels = np.arange(len(class_names))
    accs, f1s, recalls = [], [], []
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for tr, te in folds:
        model = model_factory()
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, labels=labels, average="macro", zero_division=0))
        recalls.append(recall_score(y[te], pred, labels=labels, average=None, zero_division=0))
        cm += confusion_matrix(y[te], pred, labels=labels)
    per_class = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    worst = int(np.argmin(per_class))
    return SplitResult(name, float(np.mean(accs)), float(np.std(accs)), float(np.mean(f1s)), float(np.std(f1s)),
                       class_names[worst], float(per_class[worst]), len(folds), cm)


def evaluate_all_splits(model_factory, X, y, groups: dict, class_names, seed: int = 0) -> list[SplitResult]:
    """Run every split in SPLITS. groups maps 'session'/'user'/'room'/'orientation' -> (n,) ids."""
    out = []
    for name, key, kind in SPLITS:
        folds = split_indices(kind, len(y), None if key is None else groups[key], seed=seed)
        out.append(evaluate(model_factory, X, y, folds, class_names, name))
    return out


def results_table_markdown(results: list[SplitResult], title: str = "") -> str:
    """Table 10.1 shape: split, accuracy (mean +/- std), macro F1, worst class."""
    lines = [f"**{title}**", ""] if title else []
    lines += ["| Split | Accuracy | Macro F1 | Worst class (recall) | Folds |", "|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.name} | {100 * r.acc_mean:.1f} ± {100 * r.acc_std:.1f} % | {r.f1_mean:.3f} ± {r.f1_std:.3f} "
                     f"| {r.worst_class} ({100 * r.worst_recall:.0f} %) | {r.n_folds} |")
    return "\n".join(lines)
