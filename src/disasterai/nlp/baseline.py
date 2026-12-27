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
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from disasterai.nlp.humaid import LABELS, Split
from disasterai.nlp.text import near_duplicates, normalize

FEATURES = ("words", "words + characters")
COSTS = (0.1, 0.25, 0.5, 1.0)
WEIGHTS = (None, "balanced")


def pipeline(features: str, cost: float, weight: str | None, seed: int = 0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.svm import LinearSVC

    parts = [
        (
            "words",
            TfidfVectorizer(
                preprocessor=normalize, ngram_range=(1, 2), min_df=2, sublinear_tf=True
            ),
        )
    ]
    if features == "words + characters":
        parts.append(
            (
                "characters",
                TfidfVectorizer(
                    preprocessor=normalize,
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=3,
                    sublinear_tf=True,
                ),
            )
        )
    return Pipeline(
        [
            ("features", FeatureUnion(parts)),
            ("svm", LinearSVC(C=cost, class_weight=weight, random_state=seed)),
        ]
    )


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


def evaluate(data: dict[str, Split], draws: int = 1000, seed: int = 0) -> Evaluation:
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    train, valid, test = data["train"], data["validation"], data["test"]
    validation = []
    for features in FEATURES:
        for cost in COSTS:
            for weight in WEIGHTS:
                model = pipeline(features, cost, weight, seed).fit(train.texts, train.labels)
                validation.append(
                    {
                        "features": features,
                        "cost": cost,
                        "class_weight": weight or "none",
                        **scores(valid.labels, model.predict(valid.texts)),
                    }
                )
    chosen = max(validation, key=lambda row: row["macro_f1"])

    weight = None if chosen["class_weight"] == "none" else chosen["class_weight"]
    model = pipeline(chosen["features"], chosen["cost"], weight, seed)
    model.fit(train.texts + valid.texts, train.labels + valid.labels)
    predicted = model.predict(test.texts)
    majority = DummyClassifier(strategy="most_frequent").fit(train.texts, train.labels)

    labels = [label for label in LABELS if label in set(test.labels) | set(train.labels)]
    precision, recall, f1, support = precision_recall_fscore_support(
        test.labels, predicted, labels=labels, zero_division=0
    )
    return Evaluation(
        validation=validation,
        chosen=chosen,
        test=scores(test.labels, predicted),
        majority=scores(test.labels, majority.predict(test.texts)),
        intervals=bootstrap(test.labels, predicted, draws, seed),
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
