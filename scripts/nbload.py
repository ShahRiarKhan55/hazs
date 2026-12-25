"""Loads code cells of the notebooks so that the scripts run exactly the same code."""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def code_cells(name, tag=None):
    nb = json.load(open(os.path.join(ROOT, "notebooks", name + ".ipynb"), encoding="utf8"))
    return ["".join(c["source"]) for c in nb["cells"]
            if c["cell_type"] == "code" and (tag is None or tag in c["metadata"].get("tags", []))]


def load_notebook(name, cells=None, tag=None):
    src = code_cells(name, tag)
    g = {"__name__": "notebook"}
    for i in (range(len(src)) if cells is None else cells):
        exec(src[i], g)
    return g
