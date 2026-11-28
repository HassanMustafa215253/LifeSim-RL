#!/usr/bin/env python3
"""What do the animals learn their senses mean?  Figure + table from brain_rank*.csv (+ stats_rank*.csv).

usage: python3 tools/plot_senses.py off=DIR baldwin=DIR lamarck=DIR [...] [--burn T] [--out FILE.png]

Every brain_rank*.csv in a DIR is one world. Values are in reward units: what the smell predicts is coming
(negative = danger). "Innate" is the inherited part (instinct), "learned" adds what the animal found out itself.
"toward" is the cosine between where animals that smell the odour walk and where the odour comes from: +1 walks
straight to it, -1 runs straight away, 0 ignores it.

Panels: rabbits' value of fox smell (solid) and its innate part (dashed); rabbits' value of deer smell (harmless);
foxes' value of rabbit smell (solid, dashed innate) and of deer smell; rabbits' movement relative to fox and deer
smell; rabbits' attention to fox and deer smell; rabbits and foxes over time.
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

args, burn, out = [], 7000, None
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


def load(folder, pat):
    return [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(folder, pat)))]


runs = {n: (load(d, "brain_rank*.csv"), load(d, "stats_rank*.csv")) for n, d in args}
runs = {n: v for n, v in runs.items() if v[0]}
if not runs:
    sys.exit("no brain_rank*.csv found (made by --brain nn runs)")


def mean_series(ds, col, smooth=10):
    wide = pd.concat([d.set_index("tick")[col] for d in ds], axis=1)
    return wide.mean(axis=1, skipna=True).rolling(smooth, min_periods=1).mean()


cols = [("r_fox_value", "rabbits: fox smell"), ("r_fox_innate", "  innate part"), ("r_fox_toward", "  move vs fox"),
        ("r_deer_value", "rabbits: deer smell"), ("r_deer_attn", "  attention deer"), ("r_fox_attn", "  attention fox"),
        ("f_rabbit_value", "foxes: rabbit smell"), ("f_rabbit_innate", "  innate part"),
        ("f_rabbit_toward", "  move vs rabbit"), ("f_deer_value", "foxes: deer smell")]
print(f"\nmean +- sd across worlds of each world's average after tick {burn}\n")
print("| run | worlds | rabbits | foxes | eaten / 1000 rabbit-ticks | " + " | ".join(n.strip() for _, n in cols) + " |")
print("|---|---:|---:|---:|---:|" + "---:|" * len(cols))
for name, (bs, ss) in runs.items():
    def agg(frames, col):
        v = pd.Series([f[f.tick >= burn][col].mean() for f in frames])
        return f"{v.mean():.3g} +- {v.std(ddof=1) if len(v) > 1 else 0:.2g}"
    eaten = pd.Series([1000 * s[s.tick >= burn].eaten_r.sum() / max(1, 50 * s[s.tick >= burn].rabbits.sum()) for s in ss])
    cells = [agg(ss, "rabbits"), agg(ss, "foxes"), f"{eaten.mean():.3g} +- {eaten.std(ddof=1) if len(eaten) > 1 else 0:.2g}"]
    cells += [agg(bs, c) for c, _ in cols]
    print(f"| {name} | {len(bs)} | " + " | ".join(cells) + " |")

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # fixed order, never cycled
color = {n: PALETTE[k % len(PALETTE)] for k, n in enumerate(runs)}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11})
fig, ax = plt.subplots(2, 3, figsize=(17, 8.6))


def panel(a, title, series, ylabel=None, zero=True):
    for name, (bs, ss) in runs.items():
        for col, ls, lab in series:
            src = ss if col in ("rabbits", "foxes") else bs
            m = mean_series(src, col)
            a.plot(m.index, m, color=color[name], linestyle=ls, linewidth=1.8 if ls == "-" else 1.2,
                   label=f"{name}{lab}")
    if zero:
        a.axhline(0, color="#9c9c9c", linewidth=0.8)
    a.set_title(title, loc="left"); a.set_xlabel("tick"); a.grid(True, color="#e6e6e6")
    if ylabel:
        a.set_ylabel(ylabel)
    a.legend(frameon=False, fontsize=7)


panel(ax[0][0], "Rabbits: value of fox smell", [("r_fox_value", "-", ""), ("r_fox_innate", "--", " (innate)")],
      "value (reward units)")
panel(ax[0][1], "Rabbits: value of deer smell (harmless)", [("r_deer_value", "-", ""), ("r_deer_innate", "--", " (innate)")])
panel(ax[0][2], "Foxes: value of rabbit smell", [("f_rabbit_value", "-", ""), ("f_rabbit_innate", "--", " (innate)"),
                                                ("f_deer_value", ":", " (deer smell)")])
panel(ax[1][0], "Rabbits: move toward (+) / away (-) from smell", [("r_fox_toward", "-", " fox"),
                                                                    ("r_deer_toward", ":", " deer")], "cosine")
panel(ax[1][1], "Rabbits: attention", [("r_fox_attn", "-", " fox"), ("r_deer_attn", ":", " deer")], zero=False)
panel(ax[1][2], "Population", [("rabbits", "-", " rabbits"), ("foxes", ":", " foxes x10")], zero=False)
for line in ax[1][2].get_lines():                      # foxes drawn x10 so both fit
    if line.get_label().endswith("foxes x10"):
        line.set_ydata(line.get_ydata() * 10)
ax[1][2].relim(); ax[1][2].autoscale_view()
fig.tight_layout()
if out is None:
    out = os.path.normpath(os.path.join(os.path.dirname(os.path.normpath(args[0][1])) or ".", "senses.png"))
fig.savefig(out, dpi=130)
print(f"\nwrote {out}")
