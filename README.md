# How many requests can a local LLM serve on a 2-core CPU?

[![tests](https://github.com/alexmontejodeluna/local-llm-serving-capacity/actions/workflows/tests.yml/badge.svg)](https://github.com/alexmontejodeluna/local-llm-serving-capacity/actions/workflows/tests.yml)

Picking a model is half of taking a local LLM to production. The other half is what to put around it: whether to cache prompts, how many worker processes to run, and how many requests per minute the server can take before users wait too long. This repository measures that for one concrete service: the guarded text-to-SQL API from [local-text-to-sql-eval](https://github.com/alexmontejodeluna/local-text-to-sql-eval), running Qwen2.5-Coder-1.5B-Instruct (Q4_K_M) with llama-cpp-python on a 2-vCPU cloud server with 8 GB of RAM.

The same 60 Spanish questions (18 databases from the Spider dev set) go through the full pipeline (prompt with the database schema, SQL guard, read-only execution, one repair attempt) under five set-ups. The measured times then feed a queue simulation that answers the capacity question.

![Time per request for each set-up and simulated 95th percentile response time against request rate](assets/serving_capacity.png)

## Results

| Set-up | Mean time per request | 95th percentile | Throughput at full load | Capacity with p95 ≤ 20 s | Capacity with p95 ≤ 30 s |
|---|---|---|---|---|---|
| No cache | 11.2 s | 22.2 s | 5.3 per min | 0 | 1.5 per min |
| Default cache, random order | 9.0 s | 16.3 s | 6.7 per min | 0.7 per min | 2.8 per min |
| Default cache, grouped by database | 5.8 s | 13.7 s | 10.3 per min | batch only | batch only |
| RAM cache, random order | 6.0 s | 14.6 s | 10.0 per min | 1.7 per min | **5.0 per min** |
| 2 workers × 1 thread, RAM cache | 17.8 s | 40.6 s | 6.3 per min | 0 | 0 |

Throughput is 60 requests divided by the wall-clock time of the run. Capacity is the highest Poisson arrival rate at which the simulated 95th percentile response time (waiting plus service) stays within the target. Every number comes from [`results/metrics.json`](results/metrics.json); the per-request logs are in [`results/runs/`](results/runs).

All five set-ups answered the same 26 of 60 questions correctly and needed a repair on the same 13. The final SQL was identical in all 60 requests in every set-up except one request without cache, where a different but also wrong query came out.

## What I found

**Most of a request is reading the schema, so prompt caching decides the throughput.** The prompts average 716 tokens, nearly all of it the database schema. With the RAM cache, the first request for a database took 10.5 s on average and later requests for the same database took 4.1 s.

**The default cache barely helps with real traffic.** llama-cpp-python reuses the previous prompt's prefix, which only pays off when two consecutive requests hit the same database. In random order that happened in 3 of 59 cases, so requests averaged 9.0 s against 5.8 s when the same requests were sorted by database. Sorting works for overnight batches, not for live users.

**A cache that keeps several prefixes gives random traffic the grouped speed.** With llama-cpp-python's RAM cache, random order ran at 6.0 s per request and 10.0 requests per minute, almost the same as the sorted batch, with identical SQL. For a 30-second p95 target that is 5.0 requests per minute, against 2.8 with the default cache and 1.5 with no cache.

**The RAM cache's size limit does not count most of what it stores.** My first run with a 2 GB cache was killed for lack of memory after 11 requests. Each saved state carries a copy of the logits buffer (512 rows × 151,936 vocabulary entries × 4 bytes ≈ 297 MiB here) that the limit ignores; it only counts the 20 MiB of KV state. Generation always re-evaluates at least the last prompt token, so those stored logits are never read. [`lean_ram_cache`](src/servecap/bench.py) keeps a zero-cost placeholder instead, and memory stayed flat.

**Two single-thread workers were worse than one two-thread worker.** I expected two processes to serve two users at once. On this server each request took 17.8 s instead of 6.0 s, and throughput fell from 10.0 to 6.3 per minute, with the databases split between workers so each kept its own cache. On 2 vCPUs, one process using both cores was the better layout.

**Full-load throughput overstates capacity.** The server completes 10 requests a minute when it is never idle, but with random arrivals the queue grows quickly near that rate. Keeping the 95th percentile within 30 s allows 5 requests a minute, half the full-load figure. The slow tail comes from repairs: a request that needs a second attempt takes about twice as long.

## Use it for your own numbers

```bash
pip install -e ".[dev]"
servecap capacity ram_cache_random --p95 30              # 5.0 requests/min on 1 worker
servecap capacity ram_cache_random --p95 30 --workers 2  # two such servers behind one queue
```

The second line simulates two identical 2-core servers sharing one queue with the measured RAM-cache times: 14.2 requests per minute. More than double, because a shared queue absorbs bursts better. It is a simulation, not a measurement on two machines.

## How it works

- **Workload** ([`bench.py`](src/servecap/bench.py)): 60 Spanish questions sampled with a fixed seed from the 1,034 Spider dev questions (mRAT-SQL translation), in random arrival order. Each request is timed from question to rows, repair included. A warm-up call before each run keeps one-off loading costs out of the timings.
- **Set-ups**: no cache (state reset before every call); llama-cpp-python's default prefix reuse, with the requests in random order and sorted by database; the RAM cache (2 GB) in random order; two processes with one thread each and 1 GB of RAM cache each, with every database sent to one worker.
- **Queue simulation** ([`sim.py`](src/servecap/sim.py)): 20,000 Poisson arrivals per rate, first come first served, service times drawn from the measured ones, first 1,000 discarded. A test checks it against the textbook M/M/1 result. The sorted-batch set-up is left out because live requests do not arrive sorted.

## Reproduce

```bash
pip install -e ".[llm,dev]"
servecap download    # Spider, the Spanish questions and the model, each checked against a pinned SHA-256
servecap run         # about 50 minutes on 2 vCPUs
servecap report && servecap plot
pytest
```

The timings will differ on other hardware; the comparison between set-ups is the point.

## Limitations

- One machine: a 2-vCPU cloud server (Intel Xeon at 2.30 GHz, 8 GB of RAM). Physical cores, more threads or a GPU change the worker result in particular.
- 60 requests per set-up. Spider schemas are small; real company schemas are longer, which makes caching matter more and the first request slower.
- Each worker answers one request at a time through llama-cpp-python. A server with continuous batching (for example llama.cpp's own `llama-server` with several slots) could change the worker conclusion; I did not test it.
- The simulation assumes independent service times. With the RAM cache, a request's time depends on whether its database is already cached, which depends on traffic.
- Accuracy here (26 of 60) is a check that the set-ups give the same answers, not a quality measure; see local-text-to-sql-eval for that.

## Data, model and licence

- Spider (Yu et al., 2018) and the Spanish questions from mRAT-SQL (Archanjo José and Cozman), CC BY-SA 4.0. The logs in `results/runs` quote questions and reference SQL and are shared under the same licence.
- Qwen2.5-Coder-1.5B-Instruct GGUF, Apache 2.0, pinned by revision and SHA-256.
- Code: MIT. Details in [LICENSE](LICENSE).

— Alejandro Montejo de Luna
