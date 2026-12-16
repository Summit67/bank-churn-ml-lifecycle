"""Final evaluation after model selection. Do not tune against this report."""
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from pipeline.run import read, ROOT
from pipeline.scoring import predict
from split_data import split_data

if __name__ == "__main__":
    _, _, test = split_data(pd.read_csv("data/churn.csv"))
    X = test.drop(columns="Exited").to_dict("records")
    y = test.Exited
    report = {}
    for name in ("baseline", "logreg"):
        model = read(ROOT / f"models/{name}.json")
        pred = [predict(model, row) for row in X]
        report[name] = dict(run_id=model["run_id"], rows=len(y), f1=f1_score(y, pred),
                            recall=recall_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                            matrix=confusion_matrix(y, pred).tolist())
    print(report)
    Path("artifacts/test.json").write_text(json.dumps(report, indent=2) + "\n")
