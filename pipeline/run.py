"""python -m pipeline.run all logreg"""
import json
import hashlib
import sys
import tempfile
from pathlib import Path
from pipeline.scoring import f1, predict

ROOT = Path(__file__).resolve().parents[1]
STEPS = ("prepare", "evaluate", "validate", "publish")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=2, sort_keys=True)
    Path(tmp.name).replace(path)


def inputs(name):
    if name not in ("baseline", "logreg"):
        raise ValueError("Unknown step or model")
    model = read(ROOT / f"models/{name}.json")
    rules = read(ROOT / "eval/gate_v1.json")
    cases = [json.loads(line) for line in (ROOT / "eval/cases_v1.jsonl").read_text().splitlines()]
    fingerprint = hashlib.sha256(json.dumps([model, rules, cases], sort_keys=True).encode()).hexdigest()
    folder = ROOT / "runtime" / (name + "-" + fingerprint[:16])
    return model, rules, cases, fingerprint, folder


def stage(step, name):
    if step not in STEPS:
        raise ValueError("Unknown step")
    model, rules, cases, fingerprint, folder = inputs(name)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{step}.json"
    if step == "prepare":
        valid = [c for c in cases if c["category"] != "invalid"]
        if len(valid) != 18 or len({c["id"] for c in cases}) != 20 or model["name"] != name:
            raise ValueError("Unexpected input")
        data = dict(fingerprint=fingerprint, cases=valid, run_id=model["run_id"])
    elif step == "evaluate":
        valid = read(folder / "prepare.json")["cases"]
        actual = [predict(model, c["input"]) for c in valid]
        v = model["validation"]
        if len(v["expected"]) != 1500:
            raise ValueError("Validation incomplete")
        data = dict(cases_f1=f1([c["expected"] for c in valid], actual),
                    validation_f1=f1(list(map(int, v["expected"])), list(map(int, v["actual"]))),
                    errors=[c["id"] for c, p in zip(valid, actual) if c["expected"] != p])
    else:
        metrics = read(folder / "evaluate.json")
        passed = all(metrics[key] >= rules["min_" + key] for key in ("validation_f1", "cases_f1"))
        data = dict(passed=passed, fingerprint=fingerprint, metrics=metrics, version=model["version"])
        if step == "publish":
            if not passed or read(folder / "validate.json") != data:
                raise ValueError("Release blocked")
            data["model"] = {k: v for k, v in model.items() if k != "validation"}
    save(path, data)
    print(name, step, path.name, data.get("metrics", ""), flush=True)
    if data.get("passed") is False:
        raise ValueError("Blocked by F1 thresholds")
    return path


if __name__ == "__main__":
    step, name = sys.argv[1:]
    for current in STEPS if step == "all" else (step,):
        stage(current, name)
