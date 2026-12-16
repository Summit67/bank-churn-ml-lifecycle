import json
import os
import time
import uuid
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field
from pipeline.run import ROOT, read
from pipeline.scoring import predict

RELEASE = os.getenv("RELEASE", "v1")
LIMIT = int(os.getenv("MAX_BYTES", "4096"))
NAME = os.getenv("MODEL_NAME", "logreg")
# Reuse the exact validated release built inside the image.
candidates = list((ROOT / "runtime").glob(f"{NAME}-*/publish.json")) if NAME in ("baseline", "logreg") else []
if len(candidates) != 1:
    raise RuntimeError("Expected one published candidate. Run python -m pipeline.run all logreg in a clean workspace.")
release = read(candidates[0])
model = release["model"]
if not release["passed"] or model["name"] != NAME:
    raise RuntimeError("Invalid release")
version = dict(release=RELEASE, model_version=model["version"], run_id=model["run_id"])
app = FastAPI(title="Bank Churn", version=RELEASE)


class Client(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    CreditScore: int = Field(ge=300, le=850)
    Geography: Literal["France", "Germany", "Spain"]
    Gender: Literal["Female", "Male"]
    Age: int = Field(ge=18, le=100)
    Tenure: int = Field(ge=0, le=10)
    Balance: float = Field(ge=0, le=1e8)
    NumOfProducts: int = Field(ge=1, le=4)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0, le=1e8)


class Result(BaseModel):
    request_id: str
    prediction: int
    model_version: str
    run_id: str
    release: str


@app.middleware("http")
async def audit(request: Request, call_next):
    start = time.perf_counter()
    rid = request.state.rid = uuid.uuid4().hex
    size = 0
    chunks = []
    try:
        async for chunk in request.stream():
            size += len(chunk)
            if size > LIMIT:
                break
            chunks.append(chunk)
        if size > LIMIT:
            response = JSONResponse({"error": "Request too large"}, 413)
        else:
            # Replay the bounded body to Starlette's downstream request parser.
            request._body = b"".join(chunks)
            response = await call_next(request)
    except Exception:
        response = JSONResponse({"error": "Internal service error"}, 500)
    response.headers["X-Request-ID"] = rid
    print(json.dumps(dict(request_id=rid, timestamp=time.time(), status=response.status_code,
                          endpoint=getattr(request.scope.get("route"), "path", "unknown"),
                          bytes=size, latency_ms=round((time.perf_counter()-start)*1000, 3),
                          inference_ms=getattr(request.state, "ms", None), **version)), flush=True)
    return response


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, exc):
    return JSONResponse({"error": "Invalid input", "request_id": request.state.rid,
                         "fields": [e["loc"][-1] for e in exc.errors() if e["loc"] and
                                    e["loc"][-1] in Client.model_fields]}, 422)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def get_version():
    return version


@app.post("/predict")
def score(client: Client, request: Request) -> Result:
    start = time.perf_counter()
    label = predict(model, client.model_dump())
    request.state.ms = round((time.perf_counter()-start)*1000, 4)
    return Result(prediction=label, request_id=request.state.rid, **version)
