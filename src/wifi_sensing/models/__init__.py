"""Classifiers and evaluation (Chapters 10-11, Block F)."""

from .classifiers import MODELS, make_majority, make_random_forest, make_svm
from .evaluation import SPLITS, SplitResult, evaluate, evaluate_all_splits, results_table_markdown, split_indices

__all__ = ["MODELS", "make_majority", "make_random_forest", "make_svm", "SPLITS", "SplitResult", "evaluate",
           "evaluate_all_splits", "results_table_markdown", "split_indices"]
