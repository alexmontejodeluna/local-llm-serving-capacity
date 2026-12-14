from __future__ import annotations

import json

import numpy as np

from .bench import CONFIGS, ROOT, RUNS
from .sim import max_rate, p95

SLOS = [20.0, 30.0]
BASELINE = "default_grouped"  # its SQL is the reference for "same answer"


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (RUNS / f"{name}.jsonl").read_text().splitlines()]


def summarise() -> dict:
    available = [n for n in CONFIGS if (RUNS / f"{n}.jsonl").exists()]
    base = {r["id"]: r["final_sql"] for r in load(BASELINE)} if BASELINE in available else {}
    out = {}
    for name in available:
        mode, order, workers, threads = CONFIGS[name]
        recs = load(name)
        s = np.array([r["service_s"] for r in recs])
        first = np.array([r["service_s"] for r in recs if r["first_for_database"]])
        repeat = np.array([r["service_s"] for r in recs if not r["first_for_database"]])
        wall = max(r["end"] for r in recs) - min(r["start"] for r in recs)
        row = {
            "cache": mode, "order": order, "workers": workers, "threads_per_worker": threads,
            "requests": len(recs),
            "wall_s": round(wall, 1),
            "throughput_per_min": round(len(recs) / wall * 60, 2),
            "service_mean_s": round(float(s.mean()), 2),
            "service_p50_s": round(float(np.percentile(s, 50)), 2),
            "service_p95_s": round(float(np.percentile(s, 95)), 2),
            "first_for_database_mean_s": round(float(first.mean()), 2) if len(first) else None,
            "repeat_database_mean_s": round(float(repeat.mean()), 2) if len(repeat) else None,
            "prompt_tokens_mean": round(float(np.mean([r["prompt_tokens"] for r in recs])), 1),
            "correct": round(float(np.mean([r["correct_final"] for r in recs])), 4),
            "repaired": int(sum(r["repaired"] for r in recs)),
            "same_sql_as_reference": round(float(np.mean([base.get(r["id"]) == r["final_sql"] for r in recs])), 4) if base else None,
        }
        # Grouped order is a batch pattern: live requests do not arrive sorted by database.
        if order == "random":
            row["capacity_per_min"] = {f"p95<={int(t)}s": max_rate(s, t, workers) for t in SLOS}
        else:
            row["capacity_per_min"] = None
        out[name] = row
    curves = {}
    for name in available:
        mode, order, workers, _ = CONFIGS[name]
        if order != "random":
            continue
        s = np.array([r["service_s"] for r in load(name)])
        top = workers * 60.0 / float(s.mean())
        rates = np.round(np.linspace(0.5, top * 0.97, 25), 2)
        curves[name] = [[float(x), round(p95(s, float(x), workers), 2)] for x in rates]
    summary = {"slo_seconds": SLOS, "configs": out, "p95_curves": curves}
    (ROOT / "results" / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
