"""Latency and throughput of the running service, measured from the client."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

CONTROL_BUDGET_MS = 1000 / 30


def bench(url: str, observations: np.ndarray, batch: int, clients: int, seconds: float) -> dict:
    payloads = [{"observations": observations[np.arange(i, i + batch) % len(observations)].tolist()}
                for i in range(0, 8 * batch, batch)]

    def client(index):
        latencies = []
        with httpx.Client(timeout=60) as http:
            for payload in payloads[:3]:  # warm up
                http.post(f"{url}/predict/batch", json=payload).raise_for_status()
            stop = time.perf_counter() + seconds
            while (start := time.perf_counter()) < stop:
                http.post(f"{url}/predict/batch", json=payloads[(index + len(latencies)) % 8]).raise_for_status()
                latencies.append((time.perf_counter() - start) * 1000)
        return latencies

    with ThreadPoolExecutor(clients) as pool:
        lat = np.concatenate(list(pool.map(client, range(clients))))
    p50, p95, p99 = np.percentile(lat, [50, 95, 99])
    rate = clients * 1000 / lat.mean()  # closed loop: each client always has one request in flight
    return dict(batch=batch, clients=clients, requests=len(lat), p50_ms=float(p50), p95_ms=float(p95), p99_ms=float(p99),
                requests_per_s=float(rate), observations_per_s=float(rate * batch),
                share_within_33ms=float((lat <= CONTROL_BUDGET_MS).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--samples", type=Path, help="samples.pt with real observations; random inputs otherwise")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    info = httpx.get(f"{a.url}/health").raise_for_status().json()
    if a.samples:
        import torch
        observations = torch.load(a.samples)["obs"].numpy()
    else:
        observations = np.random.default_rng(0).standard_normal((512, info["obs_dim"]))
    rows = []
    for batch, clients in ((1, 1), (8, 1), (32, 1), (1, 4)):
        rows.append(bench(a.url, observations, batch, clients, a.seconds))
        print({k: round(float(v), 2) for k, v in rows[-1].items()}, flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(dict(service=info, real_observations=bool(a.samples), results=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
