import pandas as pd
import pytest

from src.eval import drop_interval, evaluate, failure_breakdown, gate, load_episodes, wilson


def episodes(**terrains):
    """episodes(log=(successes, total)) -> episode table"""
    return pd.DataFrame([
        {"terrain": t, "success": i < k, "strict_success": False, "valid_start": True,
         "outcome": "success" if i < k else "fall", "phase": "approach"}
        for t, (k, n) in terrains.items() for i in range(n)])


def test_wilson_matches_reference_values():
    assert wilson(90, 100) == pytest.approx((0.8256, 0.9448), abs=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)


def test_drop_interval_matches_newcombe_example():
    # Newcombe (1998), method 10: 56/70 against 48/80.
    assert drop_interval(56, 70, 48, 80) == pytest.approx((0.0524, 0.3339), abs=1e-3)


def test_evaluate_counts_by_terrain():
    table = evaluate(episodes(flat=(1, 2), log=(3, 4))).set_index("terrain")
    assert table.success_rate.to_dict() == {"flat": 0.5, "log": 0.75}


def test_failure_breakdown_counts_only_failures():
    table = failure_breakdown(episodes(log=(3, 5)))
    assert table.failures.tolist() == [2] and table.share_of_terrain_failures.tolist() == [1.0]


@pytest.mark.parametrize("candidate, verdict", [((900, 1000), "PASS"), ((700, 1000), "FAIL"), ((17, 20), "UNSURE")])
def test_gate_verdicts(candidate, verdict):
    result = gate(episodes(log=(900, 1000)), episodes(log=candidate), margin=0.05)
    assert result.verdict.tolist() == [verdict]


def test_gate_catches_one_bad_terrain_hidden_by_the_average():
    base = episodes(flat=(900, 1000), log=(800, 1000))
    result = gate(base, episodes(flat=(1000, 1000), log=(700, 1000)), margin=0.05).set_index("terrain")
    assert result.verdict.to_dict() == {"flat": "PASS", "log": "FAIL"}


def test_gate_rejects_missing_terrain():
    with pytest.raises(ValueError, match="log"):
        gate(episodes(flat=(9, 10), log=(9, 10)), episodes(flat=(9, 10)), margin=0.05)


def test_load_episodes_excludes_invalid_starts(tmp_path):
    eps = episodes(flat=(2, 3))
    eps.loc[2, "valid_start"] = False
    eps.to_parquet(tmp_path / "e.parquet")
    kept, dropped = load_episodes(tmp_path / "e.parquet")
    assert (len(kept), dropped) == (2, 1)
