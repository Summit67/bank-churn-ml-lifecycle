import json
import pytest
from fastapi.testclient import TestClient
from pipeline.run import ROOT, STEPS, stage, read
from pipeline.scoring import f1

for step in STEPS:
    stage(step, "logreg")

from app import main

client = TestClient(main.app)
cases = [json.loads(s) for s in (ROOT / "eval/cases_v1.jsonl").read_text().splitlines()]


def test_health_version():
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/version").json()["model_version"] == main.model["version"]


def test_all_cases():
    expected, predicted = [], []
    for case in cases:
        r = client.post("/predict", json=case["input"])
        assert r.status_code == case.get("expected_http", 200)
        assert r.headers["x-request-id"] == r.json()["request_id"]
        if r.status_code == 200:
            expected.append(case["expected"])
            predicted.append(r.json()["prediction"])
    assert f1(expected, predicted) >= read(ROOT / "eval/gate_v1.json")["min_cases_f1"]


def test_bad_input_never_calls_model(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(main, "predict", lambda *args: calls.append(args))
    assert client.post("/predict").status_code == 422
    assert client.post("/predict", json={"extra": "PRIVATE_MARKER"}).status_code == 422
    assert client.post("/predict", content=b"x" * 4097).status_code == 413
    assert not calls
    assert "PRIVATE_MARKER" not in capsys.readouterr().out


def test_gate_and_repeat():
    for step in ("prepare", "evaluate"):
        stage(step, "baseline")
    with pytest.raises(ValueError):
        stage("validate", "baseline")
    with pytest.raises(ValueError):
        stage("publish", "baseline")
    before = stage("publish", "logreg").read_bytes()
    for step in STEPS:
        path = stage(step, "logreg")
    assert path.read_bytes() == before
