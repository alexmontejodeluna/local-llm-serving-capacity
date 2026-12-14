from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="servecap", description="Capacity of a local LLM endpoint on a CPU server.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch Spider, the Spanish questions and the model (checksums verified)")
    r = sub.add_parser("run", help="time the 60 requests under one or more set-ups")
    r.add_argument("config", nargs="*", help="default: all set-ups")
    sub.add_parser("report", help="summarise results/runs into results/metrics.json")
    sub.add_parser("plot", help="draw assets/serving_capacity.png")
    c = sub.add_parser("capacity", help="requests per minute a set-up sustains for a p95 target")
    c.add_argument("config")
    c.add_argument("--p95", type=float, default=10.0, help="target 95th percentile response time in seconds")
    c.add_argument("--workers", type=int, help="override the number of workers in the simulation")
    args = p.parse_args(argv)

    if args.cmd == "download":
        from . import bench  # noqa: F401  (sets TEXT2SQL_HOME)
        from text2sql_eval.data import download_all

        download_all([bench.MODEL_KEY])
    elif args.cmd == "run":
        from .bench import CONFIGS, run

        for name in args.config or list(CONFIGS):
            print(run(name))
    elif args.cmd == "report":
        from .report import summarise

        print(json.dumps(summarise()["configs"], indent=2))
    elif args.cmd == "plot":
        from .plotting import plot

        print(plot())
    elif args.cmd == "capacity":
        import numpy as np

        from .bench import CONFIGS
        from .report import load
        from .sim import max_rate

        workers = args.workers or CONFIGS[args.config][2]
        s = np.array([r["service_s"] for r in load(args.config)])
        print(f"{args.config}: {max_rate(s, args.p95, workers)} requests/min with p95 <= {args.p95:g} s on {workers} worker(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
