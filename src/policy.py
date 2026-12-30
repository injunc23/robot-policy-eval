"""Load the exported policy, or a clearly labelled stand-in when no artifact is configured."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

OBS_DIM, ACTION_DIM, NUM_TOKENS = 685, 66, 1


class StandIn(nn.Module):
    """Untrained network with the real policy's input and output sizes, for tests and CI only."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Sequential(nn.Linear(OBS_DIM, 64), nn.ReLU(), nn.Linear(64, ACTION_DIM))

    def forward(self, obs, noise):
        return self.net(obs)


class GraphedPolicy:
    """Records the policy's GPU work for a single observation once, then replays it with one launch.

    One action takes about 2,800 small GPU operations, which the CPU otherwise launches one by one. A graph
    has fixed input sizes, so other batch sizes run normally. Not thread-safe: calls share buffers.
    """

    @torch.inference_mode()
    def __init__(self, module, obs_dim: int, num_tokens: int, device: str):
        self.module = module
        self.obs = torch.zeros((1, obs_dim), device=device)
        self.noise = torch.zeros((1, num_tokens), device=device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.jit.optimized_execution(False):
            module(self.obs, self.noise)  # one-time setup must not be recorded
            with torch.cuda.graph(self.graph):
                self.action = module(self.obs, self.noise)

    def __call__(self, obs, noise):
        if len(obs) != 1:
            return self.module(obs, noise)
        self.obs.copy_(obs)
        self.noise.copy_(noise)
        self.graph.replay()
        return self.action.clone()


@dataclass
class Policy:
    module: nn.Module | GraphedPolicy
    name: str
    version: str
    obs_dim: int
    action_dim: int
    num_tokens: int
    device: str

    @torch.inference_mode()
    def act(self, observations: list[list[float]], seed: int) -> list[list[float]]:
        obs = torch.tensor(observations, dtype=torch.float32)
        noise = torch.rand((len(obs), self.num_tokens), generator=torch.Generator().manual_seed(seed))
        # Skip TorchScript's profiling passes: they add seconds to the first requests and gain nothing here.
        with torch.jit.optimized_execution(False):
            return self.module(obs.to(self.device), noise.to(self.device)).cpu().tolist()


def load_policy(folder: str | None = None, device: str | None = None) -> Policy:
    folder = folder or os.environ.get("POLICY_DIR")
    device = device or os.environ.get("POLICY_DEVICE", "cpu")
    if threads := os.environ.get("POLICY_THREADS"):
        torch.set_num_threads(int(threads))
    if not folder:
        return Policy(StandIn().eval().to(device), "stand-in", "untrained", OBS_DIM, ACTION_DIM, NUM_TOKENS, device)
    manifest = json.loads((Path(folder) / "manifest.json").read_text())
    module = torch.jit.load(str(Path(folder) / "policy.pt"), map_location=device).eval()
    if torch.device(device).type == "cuda":
        module = GraphedPolicy(module, manifest["obs_dim"], manifest["num_tokens"], device)
    return Policy(module, manifest["policy_name"], manifest["checkpoint_sha256"][:12], manifest["obs_dim"],
                  manifest["action_dim"], manifest["num_tokens"], device)
