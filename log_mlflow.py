"""Track both models locally. Run from the project root."""
import hashlib
import json
import os
import platform
import uuid
from pathlib import Path
from time import perf_counter

os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
from mlflow.models import infer_signature

from evaluate import evaluate


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    experiment = mlflow.set_experiment("bank-churn")
    models = {}
    scores, predictions = evaluate(fitted_models=models)
    cases = Path("eval/cases_v1.jsonl")
    example = pd.DataFrame([json.loads(cases.read_text().splitlines()[0])["input"]])
    files = ["split_data.py", "evaluate.py", "log_mlflow.py", "requirements-eda.txt",
             "requirements-mlflow.txt", "eval/gate_v1.json"]
    hashes = {path: digest(path) for path in files}
    tags = {
        "code_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "eval_version": "v1", "eval_sha256": digest(cases),
        "data_sha256": digest("data/churn.csv"), "feature_version": "v1",
    }
    output = {"experiment": experiment.name, "experiment_id": experiment.experiment_id,
              "tags": tags, "runs": {}}
    for row in scores.itertuples(index=False):
        name = row.model
        model = models[name]
        with mlflow.start_run(run_name=name, tags=tags) as run:
            estimator = model if name == "baseline" else model.steps[-1][1]
            mlflow.log_params({"split_seed": 42, "train_rows": 7000, "validation_rows": 1500,
                               "python": platform.python_version(), "sklearn": sklearn.__version__,
                               "pandas": pd.__version__, "algorithm": type(estimator).__name__,
                               **estimator.get_params()})
            metrics = {"validation_f1": row.validation_f1, "cases_f1": row.cases_f1,
                       "gate_passed": int(row.passed)}
            mlflow.log_metrics(metrics)
            mlflow.log_dict(hashes, "source_hashes.json")
            mlflow.log_dict({"cases": predictions[["id", "expected", name]].to_dict("records")},
                            "predictions.json")
            for path in files:
                mlflow.log_artifact(path, "source")
            run_id = run.info.run_id
            output["runs"][name] = {"run_id": run_id, **metrics}
            if name == "logreg" and row.passed:
                info = mlflow.sklearn.log_model(
                    model, name="churn_pipeline",
                    signature=infer_signature(example, model.predict(example)),
                    pip_requirements=[f"scikit-learn=={sklearn.__version__}",
                                      f"pandas=={pd.__version__}", f"mlflow=={mlflow.__version__}"])
                version = mlflow.register_model(info.model_uri, "BankChurn")
                if version.run_id != run_id:
                    raise RuntimeError("Registry run ID mismatch")
                uri = f"models:/BankChurn/{version.version}"
                restored = mlflow.sklearn.load_model(uri)
                start = perf_counter()
                result = int(restored.predict(example)[0])
                event = {"request_id": str(uuid.uuid4()), "run_id": run_id,
                         "model_uri": uri, "case_id": "v1-01", "prediction": result,
                         "latency_ms": round((perf_counter() - start) * 1000, 3)}
                if result != predictions.loc[0, name]:
                    raise RuntimeError("Restored model prediction mismatch")
                mlflow.log_dict(event, "request.json")
                output["request"] = event
    if "request" not in output:
        raise SystemExit("Candidate blocked by quality gate")
    Path("artifacts").mkdir(exist_ok=True)
    report = json.dumps(output, indent=2)
    Path("artifacts/mlflow.json").write_text(report + "\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
