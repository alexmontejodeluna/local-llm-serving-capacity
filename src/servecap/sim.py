"""Queue simulation: how many requests per minute a set-up can take before the 95th percentile wait gets too long.

Requests arrive at random (Poisson) and wait in one first-come-first-served queue in front of `servers`
identical workers. Each request's service time is drawn from the times measured for that set-up.
"""

from __future__ import annotations

import heapq

import numpy as np

N_ARRIVALS = 20_000
WARM_UP = 1_000


def response_times(service: np.ndarray, rate_per_min: float, servers: int = 1, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(60.0 / rate_per_min, N_ARRIVALS)
    arrivals = np.cumsum(gaps)
    work = rng.choice(service, N_ARRIVALS, replace=True)
    free = [0.0] * servers
    heapq.heapify(free)
    out = np.empty(N_ARRIVALS)
    for i, (t, s) in enumerate(zip(arrivals, work)):
        start = max(t, heapq.heappop(free))
        heapq.heappush(free, start + s)
        out[i] = start + s - t
    return out[WARM_UP:]


def p95(service: np.ndarray, rate_per_min: float, servers: int = 1) -> float:
    return float(np.percentile(response_times(service, rate_per_min, servers), 95))


def max_rate(service: np.ndarray, slo_s: float, servers: int = 1) -> float:
    """Highest arrival rate (requests per minute, 0.1 resolution) whose simulated p95 response stays within slo_s."""
    if np.percentile(service, 95) > slo_s:
        return 0.0  # even with no queue, 5% of requests take longer than the target
    lo, hi = 0.0, servers * 60.0 / float(np.mean(service))  # above hi the queue grows without limit
    while hi - lo > 0.05:
        mid = (lo + hi) / 2
        if mid > 0 and p95(service, mid, servers) <= slo_s:
            lo = mid
        else:
            hi = mid
    return round(lo, 1)
