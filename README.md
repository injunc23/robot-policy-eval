# Robot policy evaluation and serving for Forest Relay game

Evaluation and inference tooling for a humanoid locomotion policy. The policy has 202.7M parameters and walks a simulated character to a target over flat ground, fallen logs and a footbridge. It comes from Forest Relay, which fine-tunes NVIDIA's SOMA23 GPC motion prior in Isaac Lab.

This repo records rollouts in simulation, measures success and failure modes with confidence intervals, blocks regressions in CI, and serves the exported policy over HTTP.

All results below come from real checkpoints in Isaac Lab. The only stand-in is an untrained network used by CI and by the service when no policy is configured. `/health` reports it as `stand-in`.

## Results

### Success by terrain

2,048 attempts per checkpoint, seed 1, in the conditions the policy was trained for. Brackets are 95% Wilson intervals.

| Terrain | Released policy (`obstacle-avoider`) | Candidate (`log-step-on`) | Gate |
|---|---|---|---|
| Flat | 97.9% [96.1, 98.8], n=472 | 91.4% [88.5, 93.6], n=474 | FAIL |
| Logs | 96.3% [94.9, 97.3], n=945 | 77.2% [74.4, 79.7], n=950 | FAIL |
| Bridge | 97.4% [95.6, 98.5], n=469 | 81.1% [77.3, 84.4], n=476 | FAIL |

Success means crossing the obstacle, landing beyond it, and settling upright within 0.45 m of the target before the deadline (10 s, or 20 s for the bridge).

**Excluded attempts.** Some reference motions start with the character already on the ground. These attempts (162 released, 148 candidate) are excluded, and none succeeded. Counting them, the released policy scores 90.2% flat, 88.9% logs and 89.3% bridge, close to its late-training logs (89%, 87%, 88%).

### Success under pushes and wide starts

A separate run of 3,072 attempts per checkpoint, seed 2, split evenly over six conditions. The success rules are unchanged. The first row is a control and agrees with the table above.

| Start | Push | Released: flat | logs | bridge | Candidate: flat | logs | bridge |
|---|---|---|---|---|---|---|---|
| Normal | None | 99% | 97% | 99% | 93% | 78% | 81% |
| Normal | 0.5 m/s | 97% | 90% | 97% | 71% | 49% | 56% |
| Normal | 1.0 m/s | 71% | 57% | 78% | 34% | 13% | 26% |
| Wide | None | 98% | 95% | 96% | 88% | 70% | 79% |
| Wide | 0.5 m/s | 94% | 92% | 93% | 72% | 48% | 59% |
| Wide | 1.0 m/s | 79% | 59% | 79% | 35% | 15% | 16% |

- **Pushes** change the character's horizontal velocity by the given amount in a random direction every 1.5 s.
- **Wide starts** cover the middle 80% of the usable lane. Normal starts are within 0.43 m of its centre. Flat ground has no lane, so wide means within 2 m of the centre instead of 0.2 m.
- **Pushes matter much more than the start position.** The released policy handles 0.5 m/s pushes with small losses and drops sharply at 1.0 m/s.

Each cell has 107–240 attempts after excluding 501 that started on the ground. Intervals are in the [full table](reports/stress.md).

### What fails

- **The candidate mostly fails after the obstacle, not on it.** 84% of its log failures and 87% of its bridge failures happen past the far edge. Leaving the lane is the most common outcome.
- **The candidate is slower.** Its median successful bridge crossing takes 8.9 s, against 4.9 s.
- **The success rule matters.** The candidate was trained to step onto logs: pelvis over the crest and both feet bearing weight on top. It does this in 1.2% of log attempts and the released policy in none (0 of 945). The released policy steps over logs instead.

Full tables: [released](reports/obstacle-avoider.md), [candidate](reports/log-step-on.md).

### Serving latency

Measured from an HTTP client on the same machine, using observations recorded in simulation.

| Device | Batch | Clients | p50 ms | p95 ms | p99 ms | Requests/s | Actions/s |
|---|---|---|---|---|---|---|---|
| Quadro RTX 8000 | 1 | 1 | 22 | 24 | 25 | 44.4 | 44.4 |
| Quadro RTX 8000 | 8 | 1 | 62 | 66 | 74 | 16.2 | 129 |
| Quadro RTX 8000 | 32 | 1 | 128 | 137 | – | 7.8 | 249 |
| Quadro RTX 8000 | 1 | 4 | 72 | 72 | 73 | 55.3 | 55.3 |

A dash marks a percentile with too few requests behind it. Raw numbers are in [reports/](reports/).

**On the GPU, one client gets every action within the control budget.** The policy runs at 30 Hz, which allows 33 ms per step. All 445 requests met it. This covers the request only, on the same machine: it leaves out a real network, sensing and actuation, and the service has not been tested in a closed control loop. Four clients at once and larger batches do not meet it.

### How single-request latency was halved

The first version took 45 ms at the median and never met the budget. Profiling one action showed about 2,800 small GPU operations, with over 70% of GPU time spent multiplying by weight matrices.

| Version | p50 ms | p95 ms |
|---|---|---|
| First version | 45 | 56 |
| + CUDA graph | 37 | 39 |
| + shared weights read once, token lookup | 22 | 24 |

- **CUDA graph.** The GPU work for one observation is recorded once and replayed with a single launch, so the CPU no longer issues each operation. Graphs have fixed input sizes, so larger batches run without one. Replayed actions are bit-identical to normal execution.
- **Shared weights read once.** Each token needs the fine-tuned network and its frozen reference, which have the same base weights and different adapters. They now run as one batch of two.
- **Token lookup.** The original model embeds a token by multiplying a one-hot vector by a 60M-weight matrix. Selecting the column gives the same result.

The weights stay in 32-bit floats, and the policy is unchanged apart from rounding (see [Design decisions](#design-decisions)).

## Architecture

```
Isaac Lab + checkpoint ─ isaac/collect_rollouts.py ─ src/ingest.py ─ Parquet ─ src/eval.py ─ report + CI gate
                       └ isaac/export_policy.py ─ policy.pt ─ src/serve.py ─ /predict /predict/batch /health /metrics
```

`isaac/` runs inside Forest Relay's Isaac Lab environment. `src/` needs only the packages in `requirements.txt`.

## Design decisions

- **A fixed number of attempts per environment.** Stopping at a fixed time would over-count short attempts, and falls are short.
- **One task definition for every checkpoint.** Each was trained with different rewards, so training success rates are not comparable.
- **A gate per terrain.** An average can hide a regression on one terrain. The gate fails when the drop exceeds 5 points and its 95% interval excludes zero. It reports `UNSURE` when there are too few attempts to rule out such a drop.
- **CI evaluates committed attempts.** GitHub's runners cannot run Isaac Lab, so a candidate's episode table is collected on a GPU machine and committed. CI also checks that the gate rejects `log-step-on`.
- **Reproducible sampling.** The policy samples 8 tokens per action. Random noise is an input to the exported model, so the same observation and seed give the same action on a given device.
- **Exported outputs are checked against the original.** The first export changed about half of all actions on CPU, because PyTorch's fused transformer kernel uses a different GELU formula on CPU and CUDA. The export now fixes the CUDA formula. The remaining mismatches are 5 of 256 actions on CPU and 6 of 256 on CUDA, where rounding changes a sampled token.

## Quickstart

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q

# Compare the committed attempts. This exits with status 1 because the candidate is worse.
python -m src.eval --data data/episodes/log-step-on-1.parquet --baseline data/episodes/obstacle-avoider-1.parquet

# Serve the untrained stand-in on port 8000.
uvicorn src.serve:app
```

### Use a real checkpoint

This needs a [Forest Relay](https://huggingface.co/injunc/forest_relay_gpc_adapter) checkout with its Isaac Lab setup and an NVIDIA GPU. Collecting 2,048 attempts took 20–40 minutes on one RTX 8000.

```bash
export FOREST_RELAY_ROOT=/path/to/forest-relay
ASSETS=/path/to/gpc-assets
CKPT=/path/to/obstacle-avoider/inference_last.ckpt

isaac/run.sh collect_rollouts.py --checkpoint $CKPT --policy-name obstacle-avoider --assets $ASSETS --seed 1 --out $PWD/runs/obstacle-avoider-1
python -m src.ingest runs/obstacle-avoider-1

# Pushes and wide starts. The number of environments must be a multiple of 48.
isaac/run.sh collect_rollouts.py --checkpoint $CKPT --policy-name obstacle-avoider --assets $ASSETS --seed 2 --stress \
  --num-envs 384 --episodes-per-env 8 --out $PWD/runs/obstacle-avoider-stress
python -m src.ingest runs/obstacle-avoider-stress
python -m src.stress_report data/episodes/*-stress.parquet --out reports/stress.md

isaac/run.sh export_policy.py --checkpoint $CKPT --policy-name obstacle-avoider --assets $ASSETS \
  --obs $PWD/runs/obstacle-avoider-1/obs.pt --out $PWD/artifacts/obstacle-avoider

docker compose up --build   # serves artifacts/obstacle-avoider on 127.0.0.1:8000, CPU only
python -m src.benchmark --samples artifacts/obstacle-avoider/samples.pt
```

Set `POLICY_THREADS` to the number of cores on one CPU socket. To serve on a GPU, run `uvicorn` directly with `POLICY_DIR` and `POLICY_DEVICE=cuda`.

To test a new policy, commit its episode table and put the file's name, without `.parquet`, in `data/candidate.txt`.

## Limitations

- The nominal and stress runs use one seed each per checkpoint. The intervals cover variation between attempts, not between training runs.
- Policy weights are not included. They derive from NVIDIA's GPC prior, under the NVIDIA Open Model License.
