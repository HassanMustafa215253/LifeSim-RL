"""Bundle one rank's output into a single HTML file you can email or open offline.
usage: python build_standalone.py runs/series_rank0.csv runs/frames_rank0.txt ecosim_demo.html
"""
import json, sys, os
series, frames, out = sys.argv[1:4]
html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "showcase.html"), encoding="utf-8").read()
data = json.dumps({"s": open(series).read(), "f": open(frames).read()})
open(out, "w", encoding="utf-8").write(html.replace("/*DATA*/", "window.EMBED=" + data + ";"))
print("wrote", out)