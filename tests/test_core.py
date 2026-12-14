import json

import numpy as np
import pytest

from servecap.bench import CONFIGS, ROOT, split_sticky
from servecap.sim import max_rate, p95, response_times


def test_constant_service_and_slow_arrivals_mean_no_waiting():
    r = response_times(np.array([2.0]), rate_per_min=0.5)
    assert np.allclose(r, 2.0, atol=1e-9) or r.min() == pytest.approx(2.0)
    assert np.percentile(r, 50) == pytest.approx(2.0)


def test_mm1_matches_theory():
    # M/M/1: response time is exponential with rate mu - lambda; p95 = ln(20) / (mu - lambda).
    rng = np.random.default_rng(3)
    service = rng.exponential(2.0, 200_000)  # mean 2 s -> mu = 30 per minute
    lam = 15.0
    expected = np.log(20) / ((30 - lam) / 60)
    assert p95(service, lam) == pytest.approx(expected, rel=0.08)


def test_more_servers_never_reduce_capacity_and_slow_service_has_none():
    s = np.array([3.0, 4.0, 5.0, 9.0])
    assert max_rate(s, 15.0, servers=2) >= max_rate(s, 15.0, servers=1) > 0
    assert max_rate(np.array([30.0]), 10.0) == 0.0


def test_sticky_split_keeps_each_database_on_one_worker():
    reqs = [{"id": i, "db_id": db} for i, db in enumerate("aaabbbbccd")]
    parts = split_sticky(reqs, 2)
    assert sum(len(p) for p in parts) == len(reqs)
    owners = {r["db_id"]: w for w, p in enumerate(parts) for r in p}
    assert all(owners[r["db_id"]] == w for w, p in enumerate(parts) for r in p)
    assert abs(len(parts[0]) - len(parts[1])) <= 2


def test_committed_results_are_complete_and_consistent():
    m = json.loads((ROOT / "results" / "metrics.json").read_text())
    assert set(m["configs"]) == set(CONFIGS)
    for name, row in m["configs"].items():
        runs = [json.loads(x) for x in (ROOT / "results" / "runs" / f"{name}.jsonl").read_text().splitlines()]
        assert len(runs) == row["requests"] == 60
        assert row["service_mean_s"] == round(float(np.mean([r["service_s"] for r in runs])), 2)
        assert sorted(r["id"] for r in runs) == sorted(json.loads(x)["id"] for x in (ROOT / "results" / "runs" / "no_cache.jsonl").read_text().splitlines())


def test_lean_cache_drops_the_uncounted_logits_copy():
    pytest.importorskip("llama_cpp")
    from llama_cpp.llama import LlamaState

    from servecap.bench import lean_ram_cache

    cache = lean_ram_cache(capacity_bytes=10_000)
    state = LlamaState(np.zeros(4, np.intc), np.ones((512, 1000), np.single), 4, b"x" * 4000, 4000, 0)
    cache[(1, 2, 3, 4)] = state
    assert cache[(1, 2, 3, 4, 5)].scores.shape == (512, 1000)
    assert cache[(1, 2, 3, 4, 5)].scores.base is not None and cache[(1, 2, 3, 4, 5)].scores.strides[0] == 0
    for i in range(5):  # 4,000 counted bytes each: the 10,000-byte limit keeps two entries
        cache[(9, i)] = LlamaState(np.zeros(2, np.intc), np.ones((512, 1000), np.single), 2, b"x" * 4000, 4000, 0)
    assert len(cache.cache_state) == 2
