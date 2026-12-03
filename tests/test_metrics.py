import math

import pytest

from semreview.metrics import classification_report, confusion_matrix, multilabel_report, precision_recall_f1

SENTIMENTS = ["긍정", "부정", "혼합"]


def test_precision_recall_f1():
    assert precision_recall_f1({1, 2}, {2, 3}) == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert precision_recall_f1(set(), {1}) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_multilabel_report():
    # item 1 said A, B (B wrong); item 2 said A (missed B)
    r = multilabel_report({(1, "A"), (1, "B"), (2, "A")}, {(1, "A"), (2, "A"), (2, "B")}, ["A", "B", "C"])
    assert list(r.index) == ["A", "B", "micro avg", "macro avg"]          # C occurs nowhere: no row
    assert tuple(r.loc["A"]) == (1.0, 1.0, 1.0, 2) and tuple(r.loc["B"]) == (0.0, 0.0, 0.0, 1)
    assert r.loc["micro avg", "f1"] == pytest.approx(2 / 3) and r.loc["macro avg", "f1"] == 0.5
    # pairs outside the labels asked for are not scored
    assert list(multilabel_report({(1, "A"), (1, "B")}, {(1, "A")}, ["A"]).index) == ["A", "micro avg", "macro avg"]


def test_classification_report_and_confusion_matrix():
    y_true, y_pred = ["긍정", "긍정", "부정", "혼합"], ["긍정", "부정", "부정", "혼합"]
    cm = confusion_matrix(y_true, y_pred, SENTIMENTS)
    assert cm.values.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    r = classification_report(y_true, y_pred, SENTIMENTS)
    assert tuple(r.loc["긍정"]) == (1.0, 0.5, pytest.approx(2 / 3), 2)
    assert tuple(r.loc["부정"]) == (0.5, 1.0, pytest.approx(2 / 3), 1)
    assert r.loc["macro avg", "f1"] == pytest.approx(7 / 9)
    assert (r.loc["accuracy", "f1"], r.loc["accuracy", "support"]) == (0.75, 4)


def test_empty():
    r = classification_report([], [], SENTIMENTS)
    assert r.loc["accuracy", "f1"] == 0.0 and math.isnan(r.loc["macro avg", "f1"])
    assert confusion_matrix([], [], SENTIMENTS).to_numpy().sum() == 0
