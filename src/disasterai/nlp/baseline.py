"""A linear baseline for HumAID's humanitarian categories: TF-IDF and a linear SVM.

The bar any later model (multilingual transformers, in the NLP course) has to clear.

* Features: TF-IDF of word 1-2-grams, optionally with character 2-5-grams inside word
  boundaries (robust to misspellings and hashtags written together).
* Model: a linear support vector machine. A logistic regression scored the same on the
  validation split but took minutes to hours to fit; the SVM takes seconds.
* Protocol, as in the other modules: every setting fitted on train and compared on
  validation by macro F1, the chosen one refitted on train + validation and tested once.
  Macro F1 is the main score because the rare categories (requests or urgent needs,
  missing or found people) matter most in a response; the paper's weighted F1 is reported
  too.
* Speed: the settings share their features, so each TF-IDF block is fitted once for the
  whole grid; the SVMs can be fitted in parallel processes.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from disasterai.nlp.humaid import LABELS, Split
from disasterai.nlp.text import near_duplicates, normalize

FEATURES = ("words", "words + characters")
COSTS = (0.1, 0.25, 0.5, 1.0)
WEIGHTS = (None, "balanced")
BLOCKS = {"words": ("words",), "words + characters": ("words", "characters")}


def vectorizer(block: str, preprocessor=normalize):
    """TF-IDF for one block of features. With ``preprocessor=None`` the texts must already
    be normalized (nothing else is done to them, not even lower-casing)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    if block == "words":
        options = {"ngram_range": (1, 2), "min_df": 2}
    else:
        options = {"analyzer": "char_wb", "ngram_range": (2, 5), "min_df": 3}
    return TfidfVectorizer(preprocessor=preprocessor, lowercase=False, sublinear_tf=True, **options)


def svm(cost: float, weight: str | None, seed: int = 0):
    from sklearn.svm import LinearSVC

    return LinearSVC(C=cost, class_weight=weight, random_state=seed)


def pipeline(features: str, cost: float, weight: str | None, seed: int = 0):
    from sklearn.pipeline import FeatureUnion, Pipeline

    parts = [(block, vectorizer(block)) for block in BLOCKS[features]]
    return Pipeline([("features", FeatureUnion(parts)), ("svm", svm(cost, weight, seed))])


def feature_matrices(train: list[str], other: list[str]) -> dict[str, tuple]:
    """Training and other-split TF-IDF matrices for each feature set, fitting each block once.

    The settings of the grid share their features: only the SVM's cost and class weights
    change. Fitting the vectorizers once per block (and normalizing each tweet once), not
    once per setting, gives the same matrices as ``pipeline`` in a fraction of the time.
    """
    from scipy.sparse import hstack

    train, other = [normalize(t) for t in train], [normalize(t) for t in other]
    blocks = {}
    for block in BLOCKS["words + characters"]:
        fitted = vectorizer(block, preprocessor=None)
        blocks[block] = (fitted.fit_transform(train), fitted.transform(other))
    return {
        features: tuple(hstack([blocks[b][side] for b in names]).tocsr() for side in (0, 1))
        for features, names in BLOCKS.items()
    }


def scores(y: list[str], predicted: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score

    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro")),
        "weighted_f1": float(f1_score(y, predicted, average="weighted")),
    }


def f1_from_confusion(confusion: np.ndarray) -> tuple[float, float]:
    """Macro and weighted F1 from a confusion matrix (rows: truth, columns: prediction).

    As scikit-learn's ``f1_score``: the macro mean is over the categories that occur in the
    truth or the predictions, and a category with no true positives scores 0.
    """
    hits = np.diag(confusion).astype(float)
    support = confusion.sum(axis=1)
    occurring = support + confusion.sum(axis=0)
    f1 = np.divide(2 * hits, occurring, out=np.zeros_like(hits), where=occurring > 0)
    return float(f1[occurring > 0].mean()), float(f1 @ support / support.sum())


def bootstrap(
    y: list[str], predicted: np.ndarray, draws: int = 1000, seed: int = 0
) -> dict[str, list[float]]:
    """95% intervals for macro and weighted F1, resampling test tweets.

    Each resample is scored from its confusion matrix (one ``bincount``), not by
    ``f1_score``: the same numbers, 1,000 draws in under a second instead of over a minute.
    """
    rng = np.random.default_rng(seed)
    classes, codes = np.unique(np.concatenate([y, predicted]), return_inverse=True)
    k, n = len(classes), len(y)
    pairs = codes[:n] * k + codes[n:]
    macro, weighted = [], []
    for _ in range(draws):
        i = rng.integers(0, n, n)
        confusion = np.bincount(pairs[i], minlength=k * k).reshape(k, k)
        m, w = f1_from_confusion(confusion)
        macro.append(m)
        weighted.append(w)
    return {
        "macro_f1": np.percentile(macro, [2.5, 97.5]).round(4).tolist(),
        "weighted_f1": np.percentile(weighted, [2.5, 97.5]).round(4).tolist(),
    }


def top_terms(model, count: int = 8) -> dict[str, list[str]]:
    """The word features with the largest weights for each category."""
    names = model.named_steps["features"].get_feature_names_out()
    words = np.array([n.startswith("words__") for n in names])
    svm = model.named_steps["svm"]
    result = {}
    for row, label in zip(svm.coef_, svm.classes_, strict=True):
        order = np.argsort(-np.where(words, row, -np.inf))[:count]
        result[str(label)] = [names[i].removeprefix("words__") for i in order]
    return result


@dataclass
class Evaluation:
    validation: list[dict]
    chosen: dict
    test: dict[str, float]
    majority: dict[str, float]
    intervals: dict[str, list[float]]
    per_class: dict[str, dict[str, float]]
    confusion: list[list[int]]
    labels: list[str]
    terms: dict[str, list[str]]
    counts: dict[str, int]
    near_duplicates: dict[str, int] = field(default_factory=dict)


def _validate(matrices, y_train, y_valid, features, cost, weight, seed) -> dict:
    x_train, x_valid = matrices
    model = svm(cost, weight, seed).fit(x_train, y_train)
    return {
        "features": features,
        "cost": cost,
        "class_weight": weight or "none",
        **scores(y_valid, model.predict(x_valid)),
    }


def grid(train: Split, valid: Split, seed: int = 0, jobs: int = 1) -> list[dict]:
    """Every setting fitted on train and scored on validation, in ``FEATURES`` x ``COSTS`` x
    ``WEIGHTS`` order.

    With ``jobs`` > 1 the SVMs are fitted in separate processes. Not threads: liblinear
    draws its coordinate order from one random generator shared by the whole process, so
    fits running side by side in threads would not be reproducible. The matrices are sent
    to the workers pickled: joblib's default, memory-mapped temporary files, left every
    worker waiting on the development machine (Windows) with the full 20-million-entry
    matrix.
    """
    from joblib import Parallel, delayed

    matrices = feature_matrices(train.texts, valid.texts)
    settings = [(f, c, w) for f in FEATURES for c in COSTS for w in WEIGHTS]
    return Parallel(n_jobs=jobs, max_nbytes=None)(
        delayed(_validate)(matrices[f], train.labels, valid.labels, f, c, w, seed)
        for f, c, w in settings
    )


def evaluate(
    data: dict[str, Split],
    draws: int = 1000,
    seed: int = 0,
    jobs: int = 1,
    log: Callable[[str], None] | None = None,
) -> Evaluation:
    """The protocol in the module docstring. ``log``, if given, receives one line per stage
    with the seconds it took."""
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    clock = time.perf_counter()

    def stage(message: str) -> None:
        nonlocal clock
        if log is not None:
            log(f"{message} ({time.perf_counter() - clock:.1f} s)")
        clock = time.perf_counter()

    train, valid, test = data["train"], data["validation"], data["test"]
    validation = grid(train, valid, seed, jobs)
    chosen = max(validation, key=lambda row: row["macro_f1"])
    stage(
        f"{len(validation)} settings fitted on train and scored on validation; chosen: "
        f"{chosen['features']}, C={chosen['cost']}, class weights {chosen['class_weight']}"
    )

    weight = None if chosen["class_weight"] == "none" else chosen["class_weight"]
    model = pipeline(chosen["features"], chosen["cost"], weight, seed)
    model.fit(train.texts + valid.texts, train.labels + valid.labels)
    predicted = model.predict(test.texts)
    majority = DummyClassifier(strategy="most_frequent").fit(train.texts, train.labels)
    stage("chosen setting refitted on train + validation and tested")

    labels = [label for label in LABELS if label in set(test.labels) | set(train.labels)]
    precision, recall, f1, support = precision_recall_fscore_support(
        test.labels, predicted, labels=labels, zero_division=0
    )
    intervals = bootstrap(test.labels, predicted, draws, seed)
    stage(f"{draws:,} bootstrap draws")
    return Evaluation(
        validation=validation,
        chosen=chosen,
        test=scores(test.labels, predicted),
        majority=scores(test.labels, majority.predict(test.texts)),
        intervals=intervals,
        per_class={
            label: {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(s),
            }
            for label, p, r, f, s in zip(labels, precision, recall, f1, support, strict=True)
        },
        confusion=confusion_matrix(test.labels, predicted, labels=labels).tolist(),
        labels=labels,
        terms=top_terms(model),
        counts={name: len(split) for name, split in data.items()},
        near_duplicates={
            "validation in train": near_duplicates(train.texts, valid.texts),
            "test in train": near_duplicates(train.texts, test.texts),
            "test in validation": near_duplicates(valid.texts, test.texts),
        },
    )
