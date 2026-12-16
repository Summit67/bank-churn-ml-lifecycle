"""Isolated release, fault and rollback on port 8011. Requires Docker."""
import json
import statistics
import subprocess
import time
from pathlib import Path
import httpx
from smoke import check

NAME = "bank-churn-rollback-demo"


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, encoding="utf8")


def sample(release, limit):
    docker("run", "-d", "--rm", "--name", NAME, "-p", "127.0.0.1:8011:8000",
           "--cpus=1", "--memory=512m", "-e", f"RELEASE={release}",
           "-e", f"MAX_BYTES={limit}", "bank-churn:v1")
    try:
        with httpx.Client(base_url="http://127.0.0.1:8011", trust_env=False) as c:
            for _ in range(30):
                try:
                    if c.get("/health").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(1)
            payload = json.loads(Path("eval/cases_v1.jsonl").read_text().splitlines()[0])["input"]
            ids = [c.post("/predict", json=payload).headers["x-request-id"] for _ in range(20)]
        rows = [json.loads(line) for line in docker("logs", NAME).splitlines() if line.startswith("{")]
        rows = [r for r in rows if r["request_id"] in ids]
        assert len(rows) == 20
        rate = sum(r["status"] >= 400 for r in rows) / len(rows)
        p95 = sorted(r["latency_ms"] for r in rows)[18]
        times = [r["inference_ms"] for r in rows if r["inference_ms"] is not None]
        report = dict(release=release, max_bytes=limit, requests=len(rows), error_rate=rate,
                      p95_ms=p95, mean_inference_ms=statistics.mean(times) if times else None,
                      rollback=rate > 0.10 or p95 > 250, samples=rows[:3])
        if not report["rollback"]:
            report["smoke_count"] = len(check(8011)["events"])
        return report
    finally:
        docker("stop", "-t", "3", NAME)


if __name__ == "__main__":
    results = [sample("v1", 4096), sample("v2-demo", 64)]
    if results[-1]["rollback"]:
        results.append(sample("v1", 4096))
    assert [r["rollback"] for r in results] == [False, True, False]
    Path("artifacts/rollback.json").write_text(json.dumps(results, indent=2) + "\n")
    for r in results:
        print(r["release"], r["error_rate"], r["p95_ms"], r["rollback"])
