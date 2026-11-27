#!/usr/bin/env python3
"""Turn tools/bench.sh output into report figures + tables.   usage: python3 tools/plot_bench.py [bench_dir]

Reads (whichever exist): threads.csv (OpenMP strong scaling), mpi.csv (MPI weak scaling), hybrid.csv (ranks x threads).
Writes  <dir>/scaling.png  and prints Markdown tables (paste into the report).

Metrics
  speedup     S(p) = T(1) / T(p)                 efficiency E(p) = S(p) / p
  Amdahl fit  S(p) = 1 / (f + (1 - f) / p), f = serial fraction fitted by least squares on the measured S(p)
  Karp-Flatt  e(p) = (1/S - 1/p) / (1 - 1/p)    experimentally determined serial fraction for each p.
              e roughly constant -> limited by truly serial code;  e growing with p -> parallel overhead
              (synchronisation, load imbalance, shared memory bandwidth, hybrid / throttled cores).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else "bench"
paths = {k: os.path.join(d, f"{k}.csv") for k in ("threads", "mpi", "hybrid")}
data = {k: pd.read_csv(p) for k, p in paths.items() if os.path.exists(p)}
if not data:
    sys.exit(f"no bench CSVs in {d}/ (run tools/bench.sh first)")

MEAS, MODEL, REF, INK, MUTED, GRID = "#257de0", "#f47230", "#9c9c9c", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": REF, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 11,
                     "axes.spines.top": False, "axes.spines.right": False})


def amdahl(p, f):
    return 1.0 / (f + (1.0 - f) / p)


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)


panels = [k for k in ("threads", "threads_eff", "mpi", "hybrid") if k.split("_")[0] in data]
fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.2), squeeze=False)
axes = dict(zip(panels, axes[0]))

if "threads" in data:
    t = data["threads"].sort_values("threads")
    p, s = t.threads.to_numpy(float), t.speedup.to_numpy(float)
    fs = np.linspace(0, 1, 10001)
    f = fs[np.argmin([((amdahl(p, x) - s) ** 2).sum() for x in fs])]
    kf = np.where(p > 1, (1 / s - 1 / p) / (1 - 1 / np.where(p > 1, p, 2)), np.nan)
    pp = np.linspace(1, p.max(), 200)

    ax = axes["threads"]
    ax.plot(pp, pp, "--", color=REF, linewidth=1.5, label="ideal (S = p)")
    ax.plot(pp, amdahl(pp, f), color=MODEL, linewidth=2, label=f"Amdahl fit, f = {f:.1%}")
    ax.plot(p, s, "o-", color=MEAS, linewidth=2, markersize=7, markeredgecolor="white", markeredgewidth=1.5,
            label="measured", zorder=3)
    best = int(np.argmax(s))
    ax.annotate(f"best {s[best]:.2f}x @ {int(p[best])}", (p[best], s[best]), textcoords="offset points",
                xytext=(0, 10), ha="center", color=INK, fontsize=9)
    style(ax, "OpenMP strong scaling (one world)", "threads p", "speedup T(1) / T(p)")
    ax.set_xticks(p); ax.legend(frameon=False, fontsize=9, loc="upper left")

    ax = axes["threads_eff"]
    ax.plot(p, t.efficiency, "o-", color=MEAS, linewidth=2, markersize=7, markeredgecolor="white",
            markeredgewidth=1.5, label="parallel efficiency S/p")
    ax.plot(p[1:], kf[1:], "s-", color=MODEL, linewidth=2, markersize=7, markeredgecolor="white",
            markeredgewidth=1.5, label="Karp-Flatt serial fraction e")
    style(ax, "Efficiency and Karp-Flatt metric", "threads p", "fraction")
    ax.set_ylim(0, 1.05); ax.set_xticks(p); ax.legend(frameon=False, fontsize=9)

    print("\n### OpenMP strong scaling (one world)\n")
    print("| threads | wall (s) | speedup | efficiency | Karp-Flatt e | measured serial share | output identical |")
    print("|---:|---:|---:|---:|---:|---:|:---:|")
    for i, r in enumerate(t.itertuples()):
        e = "-" if r.threads == 1 else f"{kf[i]:.3f}"
        print(f"| {r.threads} | {r.wall_s:.2f} | {r.speedup:.2f} | {r.efficiency:.2f} | {e} | "
              f"{r.serial_share_pct}% | {r.identical} |")
    print(f"\nAmdahl least-squares fit: f = {f:.3f}  ->  predicted max speedup 1/f = "
          f"{(1 / f if f > 0 else float('inf')):.1f}x")

if "mpi" in data:
    m = data["mpi"].sort_values("ranks")
    ax = axes["mpi"]
    r = m.ranks.to_numpy(float)
    ax.plot(r, r, "--", color=REF, linewidth=1.5, label="ideal (linear)")
    ax.plot(r, m.throughput_speedup, "o-", color=MEAS, linewidth=2, markersize=7, markeredgecolor="white",
            markeredgewidth=1.5, label="measured")
    style(ax, "MPI weak scaling (1 world per rank)", "MPI ranks (1 thread each)", "throughput vs 1 rank")
    ax.set_xticks(r); ax.legend(frameon=False, fontsize=9, loc="upper left")
    print("\n### MPI weak scaling (one world per rank, 1 thread each)\n")
    print("| ranks | wall (s) | creature-updates/s | throughput speedup | weak efficiency |")
    print("|---:|---:|---:|---:|---:|")
    for x in m.itertuples():
        print(f"| {x.ranks} | {x.wall_s:.2f} | {float(x.updates_per_s):.3g} | {x.throughput_speedup:.2f} | "
              f"{x.weak_efficiency:.2f} |")

if "hybrid" in data:
    h = data["hybrid"].sort_values("ranks")
    ax = axes["hybrid"]
    labels = [f"{a}x{b}" for a, b in zip(h.ranks, h.threads)]
    ax.bar(labels, h.updates_per_s / 1e6, color=MEAS, width=0.6)
    for i, v in enumerate(h.updates_per_s / 1e6):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color=INK)
    style(ax, "Same cores, split as ranks x threads", "ranks x threads", "million creature-updates / s")
    ax.grid(axis="x", visible=False)
    print("\n### Hybrid MPI x OpenMP (same core budget)\n")
    print("| ranks x threads | wall (s) | creature-updates/s |")
    print("|---|---:|---:|")
    for x in h.itertuples():
        print(f"| {x.ranks} x {x.threads} | {x.wall_s:.2f} | {float(x.updates_per_s):.3g} |")

fig.tight_layout()
out = os.path.join(d, "scaling.png")
fig.savefig(out, dpi=150)
print(f"\nwrote {out}")
