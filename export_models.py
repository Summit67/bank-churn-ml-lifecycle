"""Export only learned coefficients and anonymized validation outcomes."""
import json
import os
from pathlib import Path

os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
import mlflow
import mlflow.sklearn
import pandas as pd
from split_data import split_data
from pipeline.scoring import predict
from evaluate import evaluate


def encode(model):
    prep, classifier = model.steps[0][1], model.steps[1][1]
    weights = iter(map(float, classifier.coef_[0]))
    categories = {}
    for col, values in zip(prep.transformers_[0][2], prep.named_transformers_["categories"].categories_):
        categories[col] = {str(v): next(weights) for v in values}
    scaler = prep.named_transformers_["numbers"]
    numbers = {col: [mean, scale, next(weights)] for col, mean, scale in
               zip(prep.transformers_[1][2], scaler.mean_, scaler.scale_)}
    for col in prep.transformers_[2][2]:
        numbers[col] = [0, 1, next(weights)]
    return dict(bias=float(classifier.intercept_[0]), categories=categories, numbers=numbers)


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    meta = json.loads(Path("artifacts/mlflow.json").read_text())
    uri = meta["request"]["model_uri"]
    models = {}
    evaluate(fitted_models=models)
    models["logreg"] = mlflow.sklearn.load_model(uri)
    _, val, _ = split_data(pd.read_csv("data/churn.csv"))
    X = val.drop(columns="Exited")
    Path("models").mkdir(exist_ok=True)
    for name, model in models.items():
        spec = encode(model) if name == "logreg" else {"constant": int(model.predict(X.iloc[:1])[0])}
        spec.update(name=name, run_id=meta["runs"][name]["run_id"],
                    version=uri if name == "logreg" else "baseline-v1")
        preds = model.predict(X).tolist()
        assert preds == [predict(spec, row) for row in X.to_dict("records")]
        spec["validation"] = {"expected": "".join(map(str, val.Exited)), "actual": "".join(map(str, preds))}
        Path(f"models/{name}.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
