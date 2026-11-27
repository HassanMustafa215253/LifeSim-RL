#!/usr/bin/env python3
"""Compare learning modes across seeds/ranks (what run_all.sh produces).

usage: python3 tools/compare_runs.py off=exp/off_s1/out off=exp/off_s2/out baldwin=exp/baldwin_s1/out ... [--burn 5000]

Every stats_rank*.csv inside a folder counts as one replicate (one world). Ticks before --burn are ignored.
Prints, per mode, mean +- standard deviation ACROSS replicates of each replicate's time-average, plus how many
worlds lost their rabbits / foxes, and writes compare.png (mean +- sd band over time) next to the first folder.
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

args, burn = [], 0
it = iter(sys.argv[1:])
for a in it:
    if a == "--burn":
        burn = int(next(it))
    elif "=" in a:
        args.append(a.split("=", 1))
    else:
        sys.exit(__doc__)
if not args:
    sys.exit(__doc__)

runs = {}                                   # mode -> list of DataFrames (one per world)
for mode, folder in args:
    files = sorted(glob.glob(os.path.join(folder, "stats_rank*.csv")))
    if not files:
        print(f"warning: no stats_rank*.csv in {folder}", file=sys.stderr)
    runs.setdefault(mode, []).extend(pd.read_csv(f) for f in files)

cols = [("rabbits", "rabbits"), ("foxes", "foxes"), ("r_speed", "rabbit speed"), ("r_sense", "rabbit sense"),
        ("r_energy", "rabbit energy"), ("f_energy", "fox energy"), ("eaten_r", "eaten / 50 ticks")]
print(f"\nmean +- sd across worlds of the time-average after tick {burn}\n")
print("| mode | worlds | " + " | ".join(n for _, n in cols) + " | rabbits extinct | foxes extinct |")
print("|---|---:|" + "---:|" * len(cols) + "---:|---:|")
for mode, dfs in runs.items():
    if not dfs:
        continue
    avg = pd.DataFrame([d[d.tick >= burn][[c for c, _ in cols]].mean() for d in dfs])
    ext_r = sum(int((d.rabbits == 0).any()) for d in dfs)
    ext_f = sum(int((d.foxes == 0).any()) for d in dfs)
    cells = [f"{avg[c].mean():.3g} +- {avg[c].std(ddof=1) if len(avg) > 1 else 0:.2g}" for c, _ in cols]
    print(f"| {mode} | {len(dfs)} | " + " | ".join(cells) + f" | {ext_r} | {ext_f} |")

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # fixed order, never cycled
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for k, (mode, dfs) in enumerate(runs.items()):
    if not dfs or k >= len(PALETTE):
        continue
    col = PALETTE[k]
    for ax, c in zip(axes, ["rabbits", "foxes", "r_speed"]):
        wide = pd.concat([d.set_index("tick")[c] for d in dfs], axis=1)
        m, s = wide.mean(axis=1), wide.std(axis=1).fillna(0)
        ax.plot(m.index, m, color=col, linewidth=2, label=f"{mode} (n={len(dfs)})")
        ax.fill_between(m.index, m - s, m + s, color=col, alpha=0.15, linewidth=0)
for ax, t in zip(axes, ["rabbits", "foxes", "mean rabbit speed gene"]):
    ax.set_title(t, loc="left", fontweight="bold"); ax.set_xlabel("tick")
    ax.grid(True, color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False)
    if burn:
        ax.axvline(burn, color="#9c9c9c", linestyle="--", linewidth=1)
axes[0].legend(frameon=False)
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.normpath(args[0][1])) or ".", "..", "compare.png")
out = os.path.normpath(out)
fig.savefig(out, dpi=130)
print(f"\nwrote {out}  (band = +- 1 sd across worlds; dashed line = burn-in)")
