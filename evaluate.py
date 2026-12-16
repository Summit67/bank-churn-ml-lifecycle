"""Run from the project root with Python from Anaconda."""
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from split_data import split_data


def make_model():
    preprocess = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"),
         ["Geography", "Gender", "NumOfProducts"]),
        ("numbers", StandardScaler(),
         ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]),
        ("binary", "passthrough", ["HasCrCard", "IsActiveMember"]),
    ])
    return make_pipeline(preprocess, LogisticRegression(class_weight="balanced", max_iter=1000))


def make_cases(validation):
    # Select by input and label only, independently of model predictions.
    cases = []
    for label in (0, 1):
        pool = validation[validation.Exited == label].sort_values("Age")
        edges = pool.iloc[[0, -1]]
        typical = pool.drop(edges.index).sample(7, random_state=42)
        for category, group in [("ordinary", typical), ("boundary", edges)]:
            for row in group.drop(columns="Exited").to_dict("records"):
                cases.append(dict(category=category, input=row, expected=label))
    negative = dict(cases[0]["input"], Age=-1)
    missing = cases[1]["input"].copy()
    del missing["Balance"]
    for row in (negative, missing):
        cases.append(dict(category="invalid", input=row, expected_http=422))
    return [dict(id=f"v1-{i:02}", **case) for i, case in enumerate(cases, 1)]


def evaluate(*, fitted_models=None):
    train, val, _ = split_data(pd.read_csv("data/churn.csv"))
    rules = json.loads(Path("eval/gate_v1.json").read_text())
    path = Path("eval/cases_v1.jsonl")
    cases = make_cases(val)
    if not path.exists():
        path.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf8")
    saved = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    if saved != cases:
        raise ValueError("Control set differs from v1. Check data and dependency versions.")
    valid = [case for case in saved if case["category"] != "invalid"]
    X = pd.DataFrame([case["input"] for case in valid])
    report = pd.DataFrame([{k: c[k] for k in ("id", "category", "expected")} for c in valid])
    results = []
    for name, model in [("baseline", DummyClassifier(strategy="most_frequent")),
                        ("logreg", make_model())]:
        model.fit(train.drop(columns="Exited"), train.Exited)
        if fitted_models is not None:
            fitted_models[name] = model
        pred = model.predict(val.drop(columns="Exited"))
        val_score = f1_score(val.Exited, pred)
        report[name] = model.predict(X)
        score = f1_score(report.expected, report[name])
        passed = val_score >= rules["min_validation_f1"] and score >= rules["min_cases_f1"]
        results.append(dict(model=name, validation_f1=val_score, cases_f1=score, passed=bool(passed)))
    return pd.DataFrame(results), report


if __name__ == "__main__":
    scores, predictions = evaluate()
    print(scores)
    print(predictions)
    if not scores.set_index("model").loc["logreg", "passed"]:
        raise SystemExit(1)
