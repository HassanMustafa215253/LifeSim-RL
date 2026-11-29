"""Bundle a run into ONE html file (opens offline in any browser, easy to email or put on a USB stick).

usage:
  python3 tools/stand_alone.py results ecosim_demo.html [bench_dir]
      every world (rank) in the folder: stats_rankN.csv (or series_rankN.csv) + frames_rankN.txt
  python3 tools/stand_alone.py results/stats_rank0.csv results/frames_rank0.txt ecosim_demo.html [bench_dir]
      a single world

stats_rankN.csv is preferred: it holds everything series_rankN.csv has, plus which plant colour is poisonous, the
poisonous and nutritious meals, births and deaths by cause (the poison, learning and causes-of-death charts).

bench_dir (default: the project's bench/ folder, if it exists) holds threads.csv / mpi.csv / hybrid.csv from
tools/bench.sh; they fill the "Parallel performance" tab. Pass "none" to leave that tab out.
"""
import glob
import json
import os
import re
import sys

here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


runs = []
if len(args) in (2, 3) and os.path.isdir(args[0]):
    folder, out = args[0], args[1]
    bench = args[2] if len(args) == 3 else None
    ranks = {}
    for p in glob.glob(os.path.join(folder, "*_rank*.*")):
        m = re.search(r"(series|stats|frames)_rank(\d+)\.(csv|txt)$", os.path.basename(p))
        if m:
            ranks.setdefault(int(m.group(2)), {})[m.group(1)] = p
    for k in sorted(ranks):
        r = ranks[k]
        s = r.get("stats") or r.get("series")
        if s:
            runs.append({"key": k, "s": read(s), "f": read(r["frames"]) if "frames" in r else ""})
    if not runs:
        sys.exit(f"no stats_rankN.csv / series_rankN.csv files in {folder}/ (run the simulation with --record --out {folder})")
elif len(args) in (3, 4) and not os.path.isdir(args[0]):
    series, frames, out = args[:3]
    bench = args[3] if len(args) == 4 else None
    m = re.search(r"rank(\d+)", os.path.basename(series))
    runs.append({"key": int(m.group(1)) if m else 0, "s": read(series), "f": read(frames)})
else:
    sys.exit(__doc__)

bench = bench or os.path.join(here, "..", "bench")
perf = {}
if bench != "none":
    for k in ("threads", "mpi", "hybrid"):
        p = os.path.join(bench, k + ".csv")
        if os.path.exists(p):
            perf[k] = read(p)

html = read(os.path.join(here, "showcase.html"))
payload = json.dumps({"runs": runs, "b": perf}).replace("</", "<\\/")   # "</" must not appear raw inside <script>
with open(out, "w", encoding="utf-8") as f:
    f.write(html.replace("/*DATA*/", "window.EMBED=" + payload + ";", 1))
print(f"wrote {out}: {len(runs)} world(s), performance tab: {', '.join(perf) or 'none'}")
