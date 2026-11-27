#!/usr/bin/env python3
"""Plot population and mean-gene curves from out/stats_rank*.csv.   usage: python3 tools/plot_stats.py [outdir]"""
import sys, glob
import pandas as pd
import matplotlib.pyplot as plt

out = sys.argv[1] if len(sys.argv) > 1 else "out"
files = sorted(glob.glob(f"{out}/stats_rank*.csv"))
if not files:
    sys.exit(f"no stats files in {out}/")
dfs = {f.split("stats_")[1][:-4]: pd.read_csv(f) for f in files}

fig, ax = plt.subplots(2, 5, figsize=(20, 7))
for name, d in dfs.items():
    ax[0][0].plot(d.tick, d.rabbits, label=name); ax[0][1].plot(d.tick, d.foxes, label=name)
    ax[0][2].plot(d.tick, d.plants, label=name)
    for k, g in enumerate(["speed", "sense"]):
        ax[1][k].plot(d.tick, d[f"r_{g}"], label=f"rabbit {name}")
        ax[1][k].plot(d.tick, d[f"f_{g}"].where(d.foxes > 0), "--", label=f"fox {name}")
    ax[1][2].plot(d.tick, d.r_urge, label=f"rabbit {name}"); ax[1][3].plot(d.tick, d.r_gest, label=f"rabbit {name}")
    ax[1][4].plot(d.tick, d.r_desir, label=f"rabbit {name}")
    ax[0][3].plot(d.tick, d.eaten_r, label=name)
for a, t in zip(list(ax[0][:4]) + list(ax[1]), ["rabbits", "foxes", "plants alive", "rabbits eaten / interval",
                "mean speed", "mean sense", "mean urge (rabbit)", "mean gestation (rabbit)", "mean desirability (rabbit)"]):
    a.set_title(t); a.set_xlabel("tick")
ax[0][4].axis("off"); ax[1][0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{out}/overview.png", dpi=110); print(f"wrote {out}/overview.png")
