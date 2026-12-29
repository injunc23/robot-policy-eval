"""FastAPI inference service for simulation and offline evaluation clients."""
import math
import threading
import time
from collections import deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .policy import load_policy

MAX_BATCH = 64


class PredictRequest(BaseModel):
    observation: list[float]
    seed: int = Field(0, ge=0, lt=2**63)


class BatchRequest(BaseModel):
    observations: list[list[float]] = Field(..., min_length=1, max_length=MAX_BATCH)
    seed: int = Field(0, ge=0, lt=2**63)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.policy = policy = load_policy()
    policy.act([[0.0] * policy.obs_dim], seed=0)  # warm up before reporting healthy
    app.state.lock = threading.Lock()  # one forward pass at a time; torch already uses every core
    app.state.requests = app.state.observations = 0
    app.state.latencies = deque(maxlen=10_000)
    yield


app = FastAPI(title="robot-policy-eval", lifespan=lifespan)


def run(state, observations, seed):
    policy = state.policy
    for i, row in enumerate(observations):
        if len(row) != policy.obs_dim:
            raise HTTPException(422, f"observation {i} has {len(row)} values, expected {policy.obs_dim}")
        if not all(map(math.isfinite, row)):
            raise HTTPException(422, f"observation {i} contains a non-finite value")
    start = time.perf_counter()  # includes time spent waiting for the lock
    with state.lock:
        actions = policy.act(observations, seed)
        state.latencies.append((time.perf_counter() - start) * 1000)
        state.requests += 1
        state.observations += len(observations)
    return actions


@app.get("/health")
def health(request: Request):
    p = request.app.state.policy
    return {"status": "ok", "policy": p.name, "version": p.version, "device": p.device,
            "obs_dim": p.obs_dim, "action_dim": p.action_dim}


@app.get("/metrics")
def metrics(request: Request):
    state = request.app.state
    with state.lock:
        lat, requests, observations = sorted(state.latencies), state.requests, state.observations

    def pct(p):
        return lat[max(0, math.ceil(p * len(lat)) - 1)] if lat else None

    return {"requests": requests, "observations": observations, "window": len(lat),
            "p50_ms": pct(0.50), "p95_ms": pct(0.95), "p99_ms": pct(0.99)}


@app.post("/predict")
def predict(body: PredictRequest, request: Request):
    return {"action": run(request.app.state, [body.observation], body.seed)[0],
            "version": request.app.state.policy.version}


@app.post("/predict/batch")
def predict_batch(body: BatchRequest, request: Request):
    return {"actions": run(request.app.state, body.observations, body.seed),
            "version": request.app.state.policy.version}
