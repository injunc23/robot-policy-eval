"""Checks the exported policy through the API loader. Skipped where the artifact is absent, as in CI."""
from pathlib import Path

import pytest
import torch

from src.policy import load_policy

FOLDER = Path("artifacts/obstacle-avoider")
pytestmark = pytest.mark.skipif(not (FOLDER / "policy.pt").exists(), reason="no exported policy")


def test_exported_policy_matches_the_original():
    policy = load_policy(str(FOLDER), "cpu")
    samples = torch.load(FOLDER / "samples.pt")
    with torch.inference_mode():
        actions = policy.module(samples["obs"][:64], samples["noise"][:64])
    error = (actions - samples["action"][:64]).abs().amax(dim=1)
    assert error.median() < 1e-5 and (error > 1e-3).sum() <= 4


def test_same_seed_gives_same_action():
    policy = load_policy(str(FOLDER), "cpu")
    rows = torch.load(FOLDER / "samples.pt")["obs"][:2].tolist()
    assert policy.act(rows, seed=3) == policy.act(rows, seed=3)
    assert policy.act(rows, seed=3) != policy.act(rows, seed=4)
