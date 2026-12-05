"""Summary table + plots for the RbW grid (results/rbw_*.txt).

Per run: accuracy = mean of the last LAST epochs.
Plotted: mean +- std of the accuracy over the seeds; the baseline (rho=1) of each s
is drawn as a dashed line with a +-std band. The CSV also has the per-seed drop.

Outputs (in results/plots/):
    rbw_summary.csv          every (s, P, rot, rho): n_seeds, acc mean/std, drop mean/std
    rbw_acc_grid.{png,pdf}  rows = s, columns = P, one line per rotation period
    rbw_acc_byP.{png,pdf}   one panel per s, one line per P, fixed rotation (--rot)

Usage (inside the container, from /workspace):
    python3 plot_rbw.py                 # default: rotation 5000 for the byP figure
    python3 plot_rbw.py --rot 10000 --with-none
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--last", type=int, default=10, help="average the last N epochs")
ap.add_argument("--rot", default="5000", help="rotation used in the byP figure")
ap.add_argument("--with-none", action="store_true",
                help="also plot 'no rotation' (it collapses and squeezes the y axis)")
args = ap.parse_args()

NAME = re.compile(r"rbw_s([\d.]+)_P(\d+)_rho([\d.]+)_rot(\w+?)(?:_seed(\d+))?\.txt$")


def final_acc(path):
    accs = [float(l.split()[1]) for l in open(path)
            if l.strip() and not l.startswith("#")]
    return np.mean(accs[-args.last:]) if len(accs) >= args.last else None


# acc[(s, P, rot, rho)][seed] = accuracy;  baseline[(s)][seed] = accuracy
acc = defaultdict(dict)
baseline = defaultdict(dict)
for path in glob.glob(os.path.join(args.results, "rbw_*.txt")):
    m = NAME.search(os.path.basename(path))
    if not m or "poolrand" in path:   # poolrand / sigmaS runs are not part of the grid
        continue
    s, P, rho, rot, seed = float(m[1]), int(m[2]), float(m[3]), m[4], int(m[5] or 0)
    a = final_acc(path)
    if a is None:
        continue
    if rho == 1.0:
        if P == 1 and rot == "none":
            baseline[s][seed] = a
        continue
    acc[(s, P, rot, rho)][seed] = a

rows = []
for (s, P, rot, rho), by_seed in sorted(acc.items()):
    seeds = [k for k in by_seed if k in baseline[s]]
    a = np.array([by_seed[k] for k in seeds])
    d = np.array([by_seed[k] - baseline[s][k] for k in seeds])
    rows.append(dict(s=s, P=P, rot=rot, rho=rho, n=len(seeds),
                     acc_mean=a.mean(), acc_std=a.std(ddof=1) if len(a) > 1 else 0.0,
                     drop_mean=d.mean(), drop_std=d.std(ddof=1) if len(d) > 1 else 0.0))

outdir = os.path.join(args.results, "plots")
os.makedirs(outdir, exist_ok=True)
with open(os.path.join(outdir, "rbw_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

print("baselines (mean +- std over seeds):")
for s in sorted(baseline):
    b = np.array(list(baseline[s].values()))
    print("  s=%g: %.2f +- %.2f  (%d seeds)" % (s, b.mean(), b.std(ddof=1), len(b)))

# ---------------------------------------------------------------- plotting
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
TEXT2 = "#6b6b6b"
GRID = "#e6e6e6"

ROTS = ["200", "1000", "5000", "10000", "epoch"] + (["none"] if args.with_none else [])
ROT_LABEL = {"200": "every 200", "1000": "every 1K", "5000": "every 5K",
             "10000": "every 10K", "epoch": "every epoch (60K)", "none": "no rotation"}
Ss = sorted(baseline)
Ps = sorted({r["P"] for r in rows})

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": "#222222",
    "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False,
})


def series(s, P, rot):
    pts = sorted((r["rho"], r["acc_mean"], r["acc_std"]) for r in rows
                 if r["s"] == s and r["P"] == P and r["rot"] == rot)
    return [np.array(c) for c in zip(*pts)] if pts else None


def draw(ax, s, P, rot, i, label):
    data = series(s, P, rot)
    if data is None:
        return
    x, y, e = data
    ax.errorbar(x, y, yerr=e, color=SERIES[i], marker=MARKERS[i], markersize=5,
                linewidth=2, capsize=3, elinewidth=1, label=label,
                markeredgecolor="white", markeredgewidth=1)


def finish(ax, s):
    # baseline of this s (rho=1, every cell exactly 1/s): mean line + std band
    b = np.array(list(baseline[s].values()))
    ax.axhspan(b.mean() - b.std(ddof=1), b.mean() + b.std(ddof=1), color=GRID, zorder=0)
    ax.axhline(b.mean(), color=TEXT2, linewidth=1, linestyle="--")
    ax.annotate("baseline %.2f%%" % b.mean(), xy=(0.38, b.mean()), xytext=(0, 3),
                textcoords="offset points", fontsize=8, color=TEXT2)
    ax.axvline(0.71, color=GRID, linewidth=6, zorder=0)   # measured device value
    ax.set_xticks([0.4, 0.6, 0.71, 0.8, 0.9, 0.95, 1.0])
    ax.set_xlim(0.37, 1.0)


# Figure 1: rows = s, columns = P, line per rotation
fig, axes = plt.subplots(len(Ss), len(Ps), figsize=(4.2 * len(Ps), 3.4 * len(Ss)),
                         sharex=True, sharey="row", squeeze=False)
for r_i, s in enumerate(Ss):
    for c_i, P in enumerate(Ps):
        ax = axes[r_i][c_i]
        for i, rot in enumerate(ROTS):
            draw(ax, s, P, rot, i, ROT_LABEL[rot])
        finish(ax, s)
        ax.set_title("s = %g,  P = %d" % (s, P), fontsize=10)
        if c_i == 0:
            ax.set_ylabel("test accuracy (%)")
        if r_i == len(Ss) - 1:
            ax.set_xlabel(r"$\rho = \sigma_C / \sigma_{tot}$")
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=len(ROTS), title="pool rotation")
fig.tight_layout(rect=(0, 0, 1, 0.92))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(outdir, "rbw_acc_grid." + ext), dpi=200)

# Figure 2: one panel per s, line per P, fixed rotation
fig, axes = plt.subplots(1, len(Ss), figsize=(4.6 * len(Ss), 3.6), sharey=True, squeeze=False)
for c_i, s in enumerate(Ss):
    ax = axes[0][c_i]
    for i, P in enumerate(Ps):
        draw(ax, s, P, args.rot, i, "P = %d" % P)
    finish(ax, s)
    ax.set_title("s = %g, rotation %s" % (s, ROT_LABEL[args.rot]), fontsize=10)
    ax.set_xlabel(r"$\rho = \sigma_C / \sigma_{tot}$")
axes[0][0].set_ylabel("test accuracy (%)")
axes[0][0].legend(loc="lower right", title="coin cells per automaton")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(outdir, "rbw_acc_byP." + ext), dpi=200)

print("wrote", outdir)
