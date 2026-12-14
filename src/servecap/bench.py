"""Serve the same 60 text-to-SQL requests under different cache and worker set-ups and time each one.

Every request goes through the full pipeline of local-text-to-sql-eval (prompt, SQL guard, read-only
execution, one repair attempt), so a timing is what a user of that API would wait for.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("SERVECAP_HOME", Path(__file__).resolve().parents[2]))
os.environ.setdefault("TEXT2SQL_HOME", str(ROOT))  # local-text-to-sql-eval reads data/ and models/ from here

RUNS = ROOT / "results" / "runs"
N_REQUESTS = 60
SEED = 7  # picks the 60 questions and their random arrival order
MODEL_KEY = "qwen2.5-coder-1.5b"  # Qwen2.5-Coder-1.5B-Instruct, Q4_K_M
RAM_CACHE_BYTES = 2 << 30  # total across workers: two workers get 1 GB each

CONFIGS = {
    # name: (cache mode, request order, worker processes, threads per worker)
    "no_cache": ("cold", "random", 1, 2),
    "default_random": ("prefix", "random", 1, 2),
    "default_grouped": ("prefix", "grouped", 1, 2),
    "ram_cache_random": ("ram", "random", 1, 2),
    "two_workers_ram": ("ram", "random", 2, 1),
}


def workload() -> list[dict]:
    """60 Spanish questions from the Spider dev set (mRAT-SQL translation), in random arrival order."""
    from text2sql_eval.data import load_examples

    return random.Random(SEED).sample(load_examples(), N_REQUESTS)


def ordered(requests: list[dict], order: str) -> list[dict]:
    if order == "grouped":
        return sorted(requests, key=lambda r: (r["db_id"], r["id"]))
    return list(requests)


def split_sticky(requests: list[dict], workers: int) -> list[list[dict]]:
    """Send every database to one worker (keeps its schema cached there), balancing request counts."""
    counts: dict[str, int] = {}
    for r in requests:
        counts[r["db_id"]] = counts.get(r["db_id"], 0) + 1
    load, owner = [0] * workers, {}
    for db, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        w = load.index(min(load))
        owner[db] = w
        load[w] += n
    return [[r for r in requests if owner[r["db_id"]] == w] for w in range(workers)]


def make_model(mode: str, threads: int, cache_bytes: int = RAM_CACHE_BYTES):
    from text2sql_eval.data import MODELS, MODELS_DIR
    from text2sql_eval.llm import LocalSQLModel

    class ServedModel(LocalSQLModel):
        def complete(self, messages):
            if mode == "cold":
                self._llm.reset()  # forget the previous prompt: every request is evaluated from scratch
            return super().complete(messages)

    model = ServedModel(MODELS_DIR / MODELS[MODEL_KEY].name, MODEL_KEY, n_threads=threads)
    if mode == "ram":
        model._llm.set_cache(lean_ram_cache(cache_bytes))
    return model


def lean_ram_cache(capacity_bytes: int):
    """llama-cpp-python's LlamaRAMCache, minus the logits copy it keeps with every entry.

    Each saved state carries a copy of the logits buffer (n_batch x vocabulary floats: 512 x 151,936 x 4 bytes
    = 311 MB for this model) that the cache's size limit does not count, so a "2 GB" cache grows until the
    machine runs out of memory. Generation always re-evaluates at least the last prompt token, so the stored
    logits are never read: we keep a zero-cost placeholder of the same shape instead.
    """
    import numpy as np
    from llama_cpp import LlamaRAMCache

    class LeanRAMCache(LlamaRAMCache):
        def __setitem__(self, key, value):
            n_vocab = value.scores.shape[1]
            value.scores = np.broadcast_to(np.zeros((1, n_vocab), dtype=np.single), value.scores.shape)
            super().__setitem__(key, value)

    return LeanRAMCache(capacity_bytes=capacity_bytes)


def serve(requests: list[dict], mode: str, threads: int, out: Path, cache_bytes: int = RAM_CACHE_BYTES) -> None:
    """One worker: answer the requests in order, one at a time, and log each one."""
    from text2sql_eval.benchmark import _record
    from text2sql_eval.data import db_path
    from text2sql_eval.pipeline import SQLAssistant

    model = make_model(mode, threads, cache_bytes)
    # Warm-up outside the timings: the first call pays one-off costs (memory mapping, allocations).
    model._llm.create_completion("SELECT 1", max_tokens=1)
    model._llm.reset()
    assistant = SQLAssistant(model)
    seen: set[str] = set()
    with out.open("w") as f:
        for r in requests:
            t0 = time.time()
            answer = assistant.ask(r["question_es"], db_path(r["db_id"]))
            t1 = time.time()
            rec = _record(r, "es", answer)
            rec.update({
                "start": round(t0, 3), "end": round(t1, 3), "service_s": round(t1 - t0, 3),
                "first_for_database": r["db_id"] not in seen,
                "prompt_tokens": rec["attempts"][0]["prompt_tokens"],
                "final_sql": rec["attempts"][-1]["sql"],
            })
            seen.add(r["db_id"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()


def run(name: str) -> Path:
    mode, order, workers, threads = CONFIGS[name]
    RUNS.mkdir(parents=True, exist_ok=True)
    reqs = ordered(workload(), order)
    if workers == 1:
        out = RUNS / f"{name}.jsonl"
        serve(reqs, mode, threads, out)
        return out
    parts = split_sticky(reqs, workers)
    procs = []
    for w, part in enumerate(parts):
        spec = RUNS / f"{name}.w{w}.json"
        spec.write_text(json.dumps({"ids": [r["id"] for r in part], "mode": mode, "threads": threads,
                                    "cache_bytes": RAM_CACHE_BYTES // workers}))
        procs.append(subprocess.Popen([sys.executable, "-m", "servecap.bench", "worker", str(spec)]))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError(f"worker failed with exit code {p.returncode}")
    out = RUNS / f"{name}.jsonl"
    with out.open("w") as f:
        for w in range(workers):
            for line in (RUNS / f"{name}.w{w}.jsonl").read_text().splitlines():
                rec = json.loads(line)
                rec["worker"] = w
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            (RUNS / f"{name}.w{w}.jsonl").unlink()
            (RUNS / f"{name}.w{w}.json").unlink()
    return out


def _worker(spec_path: str) -> None:
    spec = json.loads(Path(spec_path).read_text())
    by_id = {r["id"]: r for r in workload()}
    serve([by_id[i] for i in spec["ids"]], spec["mode"], spec["threads"], Path(spec_path).with_suffix(".jsonl"),
          spec["cache_bytes"])


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        _worker(sys.argv[2])
    else:
        for name in sys.argv[1:]:
            t = time.time()
            print(name, run(name), round(time.time() - t, 1), flush=True)
