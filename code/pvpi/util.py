"""Paths, parallel map, result cache and plotting style shared by the workflow."""
import os, sys, json, time, platform, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # .../code
REPO = os.path.dirname(CODE)
FIGS = os.path.join(REPO, "figs")
DATA = os.path.join(CODE, "data")
DIAG = os.path.join(CODE, "data", "diagnostics")
for _d in (DATA, DIAG):
    os.makedirs(_d, exist_ok=True)
# legacy library folders importable from anywhere
for _sub in ("continuum_and_lattice", "open_problems", os.path.join("open_problems", "part2")):
    _p = os.path.join(CODE, _sub)
    if _p not in sys.path:
        sys.path.append(_p)


def njobs():
    return int(os.environ.get("PVPI_JOBS", os.cpu_count() or 1))


def pmap(fn, items, jobs=None, chunksize=1):
    """Parallel map over processes (falls back to serial for jobs=1)."""
    items = list(items)
    jobs = min(jobs or njobs(), len(items)) or 1
    if jobs == 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(fn, items, chunksize=chunksize))


def _key(params):
    return hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:10]


def cached(name, params, compute, force=False):
    """Load data/<name>.json if it was produced with the same parameters, else compute and store it.
    `compute()` must return a JSON-serialisable dict."""
    path = os.path.join(DATA, name + ".json")
    if not force and os.path.exists(path):
        d = json.load(open(path))
        if d.get("_meta", {}).get("key") == _key(params):
            return d
    t0 = time.time()
    d = compute()
    d["_meta"] = dict(key=_key(params), params=params, seconds=round(time.time() - t0, 1),
                      host=platform.node(), date=time.strftime("%Y-%m-%d %H:%M"), jobs=njobs())
    json.dump(d, open(path, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return d


def write_diagnostics(name, diag):
    path = os.path.join(DIAG, name + ".json")
    json.dump(diag, open(path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    return path


C = ["#1f4e79", "#c0392b", "#2e8b57", "#8e44ad", "#d68910", "#5d6d7e"]   # palette of the paper's figures


def style():
    """Matplotlib style shared by all figures of the paper (same as continuum_and_lattice/style.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "cm", "font.size": 9,
        "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.7, "lines.linewidth": 1.3, "figure.dpi": 150, "savefig.bbox": "tight",
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "axes.prop_cycle": matplotlib.cycler(color=C),
    })
    return plt


trapz = (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)
