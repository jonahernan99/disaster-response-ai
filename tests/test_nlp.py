"""Crisis-message classification on HumAID-shaped data (small Parquet files made here)."""

import pytest

from disasterai.nlp import humaid

duckdb = pytest.importorskip("duckdb")


def write_parquet(path, rows):
    with duckdb.connect() as conn:
        conn.execute("create table t (tweet_text varchar, class_label varchar)")
        conn.executemany("insert into t values (?, ?)", rows)
        conn.execute(f"copy t to '{path.as_posix()}' (format parquet)")
    return path


def test_read_split_keeps_order_and_drops_empty_rows(tmp_path):
    path = write_parquet(
        tmp_path / "x.parquet",
        [
            ("Bridge down on Route 9 #flood", "infrastructure_and_utility_damage"),
            (None, "caution_and_advice"),
            ("Praying for everyone", "sympathy_and_support"),
            ("no label", None),
        ],
    )
    split = humaid.read_split(path)
    assert split.texts == ["Bridge down on Route 9 #flood", "Praying for everyone"]
    assert split.labels == ["infrastructure_and_utility_damage", "sympathy_and_support"]
    assert len(split) == 2


def test_read_split_refuses_unknown_labels(tmp_path):
    path = write_parquet(tmp_path / "x.parquet", [("hello", "dont_know_cant_judge")])
    with pytest.raises(ValueError, match="dont_know_cant_judge"):
        humaid.read_split(path)


def test_read_humaid_reads_the_three_splits(tmp_path):
    for split in humaid.SPLITS:
        write_parquet(tmp_path / humaid.filename(split), [(f"{split} text", "not_humanitarian")])
    data = humaid.read_humaid(tmp_path)
    assert list(data) == ["train", "validation", "test"]
    assert data["test"].texts == ["test text"]


def test_humaid_is_a_listed_source():
    from disasterai.sources import raw_sources

    listed = {s.filename: s for s in raw_sources()}
    test = listed["humaid-test.parquet"]
    assert test.url.endswith("/data/test-00000-of-00001.parquet")
    assert "non-commercial" in test.licence


def test_normalize_replaces_links_and_users_and_keeps_hashtag_words():
    from disasterai.nlp.text import normalize

    text = "RT @RedCross: Shelters open &amp; ready #HurricaneDorian https://t.co/AbC123"
    assert normalize(text) == (
        "atuser : shelters open & ready #hurricanedorian hurricanedorian httpurl"
    )
    assert normalize("Artists help") == "artists help"  # "rt" only as a whole leading word


def test_near_duplicates_ignore_links_users_and_retweets():
    from disasterai.nlp.text import duplicate_key, near_duplicates

    original = "Roads closed in Houston! Stay safe https://t.co/one"
    copy = "RT @news: roads closed in Houston, stay safe http://t.co/two"
    assert duplicate_key(original) == duplicate_key(copy) == "roads closed in houston stay safe"
    assert near_duplicates([original, "other"], [copy, "something new"]) == 1


KEYWORDS = {
    "infrastructure_and_utility_damage": ["bridge", "collapsed", "power", "outage"],
    "sympathy_and_support": ["praying", "thoughts", "hearts", "love"],
    "requests_or_urgent_needs": ["need", "water", "urgent", "please"],
    "not_humanitarian": ["football", "movie", "lunch", "music"],
}


def synthetic_splits(seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    filler = ["the", "today", "city", "storm", "people", "news", "now", "here"]

    def split(n):
        texts, labels = [], []
        for _ in range(n):
            label = list(KEYWORDS)[rng.integers(len(KEYWORDS))]
            words = list(rng.choice(KEYWORDS[label], 2)) + list(rng.choice(filler, 5))
            rng.shuffle(words)
            texts.append(" ".join(words) + f" https://t.co/{rng.integers(1000)}")
            labels.append(label)
        return humaid.Split(texts, labels)

    return {"train": split(400), "validation": split(100), "test": split(200)}


def test_evaluate_learns_the_categories_and_reports_everything():
    from disasterai.nlp.baseline import COSTS, FEATURES, WEIGHTS, evaluate

    result = evaluate(synthetic_splits(), draws=50)
    assert len(result.validation) == len(FEATURES) * len(COSTS) * len(WEIGHTS)
    assert result.chosen["macro_f1"] == max(r["macro_f1"] for r in result.validation)
    assert result.test["macro_f1"] > 0.9 > result.majority["macro_f1"]
    low, high = result.intervals["macro_f1"]
    assert low <= result.test["macro_f1"] <= high
    assert result.labels == [label for label in humaid.LABELS if label in KEYWORDS]
    assert sum(map(sum, result.confusion)) == 200
    assert sum(c["support"] for c in result.per_class.values()) == 200
    for label, words in KEYWORDS.items():  # each category's own words weigh most
        assert set(result.terms[label][:2]) <= set(words)
    assert result.counts == {"train": 400, "validation": 100, "test": 200}
    assert set(result.near_duplicates) == {
        "validation in train",
        "test in train",
        "test in validation",
    }


def test_shared_features_are_the_pipelines_features():
    from disasterai.nlp.baseline import FEATURES, feature_matrices, pipeline

    data = synthetic_splits()
    train, valid = data["train"].texts, data["validation"].texts
    shared = feature_matrices(train + ["RT @x: CAPITALS &amp; #HashTag"], valid)
    for features in FEATURES:
        union = pipeline(features, 1.0, None).named_steps["features"]
        expected = union.fit_transform(train + ["RT @x: CAPITALS &amp; #HashTag"])
        x_train, x_valid = shared[features]
        assert (x_train != expected).nnz == 0
        assert (x_valid != union.transform(valid)).nnz == 0


def test_grid_gives_the_same_scores_in_parallel():
    from disasterai.nlp.baseline import grid

    data = synthetic_splits()
    serial = grid(data["train"], data["validation"], jobs=1)
    assert grid(data["train"], data["validation"], jobs=2) == serial
    assert [row["features"] for row in serial[:1] + serial[-1:]] == ["words", "words + characters"]


def test_bootstrap_matches_scikit_learn_f1():
    import numpy as np
    from sklearn.metrics import confusion_matrix, f1_score

    from disasterai.nlp.baseline import bootstrap, f1_from_confusion

    rng = np.random.default_rng(1)
    # "d" is only ever predicted and "e" only true: both count in the macro mean
    y = list(rng.choice(["a", "b", "c", "e"], 300, p=[0.5, 0.3, 0.18, 0.02]))
    predicted = np.where(rng.random(300) < 0.7, y, rng.choice(["a", "b", "d"], 300))
    macro, weighted = f1_from_confusion(confusion_matrix(y, predicted))
    assert macro == pytest.approx(f1_score(y, predicted, average="macro"))
    assert weighted == pytest.approx(f1_score(y, predicted, average="weighted"))

    draws, seed, truth = 40, 3, np.array(y)
    expected = {"macro_f1": [], "weighted_f1": []}
    sample = np.random.default_rng(seed)
    for _ in range(draws):  # the scikit-learn way, with the same resamples
        i = sample.integers(0, len(y), len(y))
        for average in ("macro", "weighted"):
            score = f1_score(truth[i], predicted[i], average=average, zero_division=0)
            expected[f"{average}_f1"].append(score)
    result = bootstrap(y, predicted, draws=draws, seed=seed)
    for name, scores in expected.items():
        assert result[name] == np.percentile(scores, [2.5, 97.5]).round(4).tolist()


def test_report_and_cli(tmp_path, capsys):
    import json

    from disasterai.cli import main

    data = synthetic_splits()
    for split, part in data.items():
        write_parquet(
            tmp_path / humaid.filename(split), list(zip(part.texts, part.labels, strict=True))
        )
    out = tmp_path / "crisis_text"
    command = ["crisis-text", "--raw", str(tmp_path), "--out", str(out), "--draws", "50"]
    assert main([*command, "--jobs", "1"]) == 0
    printed = capsys.readouterr()
    assert "test macro F1" in printed.out
    stages = printed.err.splitlines()  # one line per stage, with its seconds
    assert len(stages) == 3 and all(line.endswith(" s)") for line in stages)
    assert stages[0].startswith("16 settings fitted on train and scored on validation; chosen: ")
    assert stages[2].startswith("50 bootstrap draws")

    readme = (out / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("# Module 5 (started early): sorting crisis tweets")
    assert "| TF-IDF + linear SVM |" in readme and "**The largest confusions**" in readme
    assert "https://t.co" not in readme  # no tweet is quoted
    assert "**Requests or urgent needs is the category responders most need to see" in readme
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert res["counts"]["test"] == 200
    for name in ("per_class", "confusion"):
        assert (out / "figures" / f"{name}.png").stat().st_size > 10_000


def test_confusions_are_shares_of_the_true_category():
    from disasterai.nlp.report import confusions

    res = {"labels": ["a", "b", "c"], "confusion": [[8, 2, 0], [1, 1, 0], [0, 0, 5]]}
    top = confusions(res, count=2)
    assert [(c["true"], c["predicted"]) for c in top] == [("b", "a"), ("a", "b")]
    assert top[0]["share"] == 0.5 and top[1]["tweets"] == 2
