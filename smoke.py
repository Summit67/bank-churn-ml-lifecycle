"""Exercise a running service on loopback. Do not log customer input."""
import json
import time
import sys
from pathlib import Path
import httpx


def check(port=8010, stress=False):
    cases = [json.loads(s) for s in Path("eval/cases_v1.jsonl").read_text().splitlines()]
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=3) as c:
        for _ in range(30):
            try:
                if c.get("/health").json()["status"] == "ok":
                    break
            except httpx.TransportError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError("No healthy service")
        version = c.get("/version").raise_for_status().json()
        events = []
        for case in ([cases[18]] * 20 if stress else cases):
            r = c.post("/predict", json=case["input"])
            if r.status_code != case.get("expected_http", 200):
                raise ValueError(r.status_code)
            result = r.json()
            assert result["request_id"] == r.headers["x-request-id"]
            if r.status_code == 200:
                assert result["model_version"] == version["model_version"]
                assert result["prediction"] in (0, 1)
            events.append(dict(case=case["id"], status=r.status_code, **result))
    return dict(**version, events=events)


if __name__ == "__main__":
    print(json.dumps(check(int(sys.argv[1]) if len(sys.argv)>1 else 8010), indent=2))
