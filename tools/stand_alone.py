"""Bundle one rank's output (and the parallel-performance results) into a single HTML file you can email or open offline.

usage: python3 tools/stand_alone.py results/series_rank0.csv results/frames_rank0.txt ecosim_demo.html [bench_dir]

bench_dir (default: the project's bench/ folder, if it exists) holds threads.csv / mpi.csv / hybrid.csv from
tools/bench.sh; they fill the "How it runs in parallel" card. Pass "none" to leave that card out.
"""
import json
import os
import sys

if len(sys.argv) not in (4, 5):
    sys.exit(__doc__)
series, frames, out = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
bench = sys.argv[4] if len(sys.argv) == 5 else os.path.join(here, "..", "bench")

html = open(os.path.join(here, "showcase.html"), encoding="utf-8").read()
data = {"s": open(series, encoding="utf-8").read(), "f": open(frames, encoding="utf-8").read(), "b": {}}
if bench != "none":
    for k in ("threads", "mpi", "hybrid"):
        p = os.path.join(bench, k + ".csv")
        if os.path.exists(p):
            data["b"][k] = open(p, encoding="utf-8").read()
# "</" must not appear raw inside a <script> block
payload = json.dumps(data).replace("</", "<\\/")
open(out, "w", encoding="utf-8").write(html.replace("/*DATA*/", "window.EMBED=" + payload + ";"))
print("wrote", out, "(performance card: " + (", ".join(data["b"]) or "none") + ")")
