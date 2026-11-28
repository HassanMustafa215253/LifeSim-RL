#!/usr/bin/env python3
"""Does lifetime learning pay?  Figure + table for the changing-world experiment (tools/learn_exp.sh runs it).

usage: python3 tools/plot_learning.py off=DIR baldwin=DIR lamarck=DIR [rule=DIR] [static_off=DIR ...]
                                      [--burn T] [--out FILE.png]

Every stats_rank*.csv in a DIR is one world (replicate). A name starting with "static" is a --env static run (the
control: nothing to learn). Ticks before --burn (default: 2000 after the poison starts) are ignored.

Panels
  1. learning curve: share of plant meals that were poisonous, against ticks since the poisonous colour last
     flipped (stats rows are 50 ticks, so the first 50 ticks are left out: that row mixes meals from before the flip).
     A learner starts near chance (it trusts the colour that just turned bad) and then recovers; without learning
     the line stays at 50%. Only the changing-world runs have this panel.
  2. rabbits over time (mean +- sd band across worlds); the dashed line is where the poison starts.
  3. mean rabbits after the burn-in, changing world vs static world.
Prints a Markdown table: mean +- sd across worlds.
"""
import glob
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

args, burn, out = [], None, None
it = iter(sys.argv[1:])
for a in it:
    if a == "--burn":
        burn = int(next(it))
    elif a == "--out":
        out = next(it)
    elif "=" in a:
        args.append(a.split("=", 1))
    else:
        sys.exit(__doc__)
if not args:
    sys.exit(__doc__)

runs = {}                                   # name -> list of DataFrames (one per world)
for name, folder in args:
    files = sorted(glob.glob(os.path.join(folder, "stats_rank*.csv")))
    if not files:
        print(f"warning: no stats_rank*.csv in {folder}", file=sys.stderr)
    runs[name] = [pd.read_csv(f) for f in files]
    for d in runs[name]:
        if "good_plant" not in d:
            sys.exit(f"{folder}: no good_plant column (made by an older ecosim)")

# where the poison starts: first row with good_plant >= 0 in any changing-world run
starts = [int(d.tick[d.good_plant >= 0].iloc[0]) for n, ds in runs.items() if not n.startswith("static")
          for d in ds if (d.good_plant >= 0).any()]
onset = min(starts) if starts else 0
if burn is None:
    burn = onset + 2000

BIN, HORIZON = 50, 1000


def since_flip(d):
    """ticks since the poisonous colour last flipped (NaN before the first poisonous tick)"""
    g = d.good_plant.to_numpy()
    t = d.tick.to_numpy()
    last, res = None, np.full(len(d), np.nan)
    for k in range(len(d)):
        if g[k] >= 0 and (k == 0 or g[k] != g[k - 1]):
            last = t[k] - 25                 # the flip happened somewhere inside this 50-tick row
        if g[k] >= 0 and last is not None:
            res[k] = t[k] - last
    return res


def curve(ds):
    """poisonous share of meals per BIN ticks since a flip, pooled over all worlds (after the burn-in)"""
    good = np.zeros(HORIZON // BIN); bad = np.zeros(HORIZON // BIN)
    for d in ds:
        s = since_flip(d)
        keep = (d.tick >= burn).to_numpy() & ~np.isnan(s)
        b = np.minimum((s[keep] // BIN).astype(int), HORIZON // BIN - 1)
        np.add.at(good, b, d.meals_good.to_numpy()[keep])
        np.add.at(bad, b, d.meals_poison.to_numpy()[keep])
    with np.errstate(invalid="ignore", divide="ignore"):
        c = 100 * bad / (good + bad)
    c[0] = np.nan          # the stats row that contains the flip mixes meals from before it: leave it out
    return c


def per_world(d):
    a = d[d.tick >= burn]
    m = a.meals_good.sum() + a.meals_poison.sum()
    rt = a.rabbits.sum() * 50.0
    return {"rabbits": a.rabbits.mean(), "foxes": a.foxes.mean(), "fox_alive_end": float(d.foxes.iloc[-1] > 0),
            "poison_pct": 100 * a.meals_poison.sum() / m if m else float("nan"),
            "starved_per_k": 1000 * a.starve_r.sum() / rt if rt else float("nan"),
            "eaten_per_k": 1000 * a.eaten_r.sum() / rt if rt else float("nan")}


print(f"\nmean +- sd across worlds, ticks >= {burn} (poison starts at tick {onset})\n")
cols = ["rabbits", "foxes", "fox_alive_end", "poison_pct", "starved_per_k", "eaten_per_k"]
print("| run | worlds | " + " | ".join(cols) + " |")
print("|---|---:|" + "---:|" * len(cols))
summary = {}
for name, ds in runs.items():
    if not ds:
        continue
    t = pd.DataFrame([per_world(d) for d in ds])
    summary[name] = t
    cells = []
    for c in cols:
        if c == "fox_alive_end":
            cells.append(f"{int(t[c].sum())}/{len(t)}")
        elif t[c].isna().all():
            cells.append("-")
        else:
            cells.append(f"{t[c].mean():.3g} +- {t[c].std(ddof=1) if len(t) > 1 else 0:.2g}")
    print(f"| {name} | {len(ds)} | " + " | ".join(cells) + " |")

PALETTE = ["#9c9c9c", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # fixed order, never cycled
color = {}
for k, name in enumerate(n for n in runs if not n.startswith("static")):
    color[name] = PALETTE[k % len(PALETTE)]
for name in runs:
    if name.startswith("static"):
        base = name.split("_", 1)[1] if "_" in name else name
        color[name] = color.get(base, "#6b6b6b")

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11})
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
ax = axes[0]
x = (np.arange(HORIZON // BIN) + 0.5) * BIN
for name, ds in runs.items():
    if name.startswith("static") or not ds:
        continue
    ax.plot(x, curve(ds), color=color[name], linewidth=2, label=name)
ax.axhline(50, color="#9c9c9c", linestyle=":", linewidth=1)
ax.set_title("Poisonous share of plant meals", loc="left")
ax.set_xlabel("ticks since the poisonous colour flipped"); ax.set_ylabel("% of plant meals")
ax.set_ylim(0, 70); ax.legend(frameon=False); ax.grid(True, color="#e6e6e6")

ax = axes[1]
for name, ds in runs.items():
    if not ds:
        continue
    wide = pd.concat([d.set_index("tick").rabbits for d in ds], axis=1)
    m, s = wide.mean(axis=1), wide.std(axis=1).fillna(0)
    ls = "--" if name.startswith("static") else "-"
    ax.plot(m.index, m, color=color[name], linewidth=1.8, linestyle=ls, label=name)
    ax.fill_between(m.index, m - s, m + s, color=color[name], alpha=0.12, linewidth=0)
ax.axvline(onset, color="#6b6b6b", linestyle="--", linewidth=1)
ax.set_title("Rabbits (dashed: static world)", loc="left"); ax.set_xlabel("tick")
ax.legend(frameon=False, fontsize=8); ax.grid(True, color="#e6e6e6")

ax = axes[2]
names = list(summary)
vals = [summary[n].rabbits.mean() for n in names]
errs = [summary[n].rabbits.std(ddof=1) if len(summary[n]) > 1 else 0 for n in names]
bars = ax.bar(range(len(names)), vals, yerr=errs, color=[color[n] for n in names], capsize=3)
for b, n in zip(bars, names):
    if n.startswith("static"):
        b.set_hatch("//"); b.set_alpha(0.6)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha="right")
ax.set_title(f"Mean rabbits after tick {burn}", loc="left"); ax.grid(True, axis="y", color="#e6e6e6")

fig.tight_layout()
if out is None:
    out = os.path.normpath(os.path.join(os.path.dirname(os.path.normpath(args[0][1])) or ".", "learning.png"))
fig.savefig(out, dpi=130)
print(f"\nwrote {out}")
