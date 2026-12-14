from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .bench import ROOT  # noqa: E402

LABELS = {
    "no_cache": "No cache",
    "default_random": "Default cache, random order",
    "default_grouped": "Default cache, grouped by database",
    "ram_cache_random": "RAM cache, random order",
    "two_workers_ram": "2 workers × 1 thread, RAM cache",
}
COLORS = {
    "no_cache": "#9aa0a6",
    "default_random": "#7c9cbf",
    "default_grouped": "#1a5fb4",
    "ram_cache_random": "#f47230",
    "two_workers_ram": "#2e9d5b",
}


def plot() -> str:
    m = json.loads((ROOT / "results" / "metrics.json").read_text())
    cfg = m["configs"]
    names = [n for n in LABELS if n in cfg][::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.05, 1]})
    y = range(len(names))
    a.barh(y, [cfg[n]["service_mean_s"] for n in names], color=[COLORS[n] for n in names], height=0.6)
    a.scatter([cfg[n]["service_p95_s"] for n in names], y, marker="|", s=300, color="#202124", zorder=3, label="95th percentile")
    for i, n in enumerate(names):
        a.text(cfg[n]["service_p95_s"] + 0.3, i, f"mean {cfg[n]['service_mean_s']:.1f} s · {cfg[n]['throughput_per_min']:.1f}/min",
               va="center", fontsize=9)
    a.set_yticks(list(y), [LABELS[n] for n in names])
    a.set_xlabel("Seconds per request (one at a time)")
    a.set_xlim(0, max(cfg[n]["service_p95_s"] for n in names) * 1.75)
    a.legend(frameon=False, loc="upper right", fontsize=9)
    a.set_title("Time per request and throughput", loc="left", fontsize=11)
    for name, pts in m["p95_curves"].items():
        xs, ys = zip(*pts)
        b.plot(xs, ys, color=COLORS[name], lw=2, label=LABELS[name])
    for slo in m["slo_seconds"]:
        b.axhline(slo, color="#5f6368", lw=0.8, ls="--")
        b.text(0.99, slo + 0.6, f"p95 target {slo:g} s", fontsize=8, color="#5f6368", ha="right",
               transform=b.get_yaxis_transform())
    b.set_ylim(0, 60)
    b.set_xlabel("Requests per minute (random arrivals)")
    b.set_ylabel("95th percentile response time (s)")
    b.set_title("Simulated queue with the measured times", loc="left", fontsize=11)
    b.legend(frameon=False, fontsize=8.5, loc="lower right")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Serving a local text-to-SQL model on 2 CPU cores: Qwen2.5-Coder-1.5B Q4_K_M, 60 Spanish requests",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    out = ROOT / "assets" / "serving_capacity.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    return str(out)
