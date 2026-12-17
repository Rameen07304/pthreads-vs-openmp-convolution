"""analyze.py - turns results/bench_<N>.csv (+ results/overhead.csv) into tables and charts.

usage:  python analyze.py results/bench_1000.csv [results/overhead.csv]
Writes into results/:  summary.csv, sir_table.md, fig1..fig5 (.png)
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

bench_csv = sys.argv[1]
over_csv = sys.argv[2] if len(sys.argv) > 2 else "results/overhead.csv"
OUT = os.path.dirname(bench_csv) or "."
CORES = os.cpu_count()

# ---- look: one color per FRAMEWORK, line style per MODE; recessive grid ----
C = {"pthread": "#2a78d6", "openmp": "#eb6834"}                 # blue, orange
MODE_STYLE = {"simple": ("-", "o"), "mutex": ("--", "s"), "combine": (":", "^")}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e5e4e0"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 10})
GRAN_TITLE = {"images": "Across images (each thread takes whole images)",
              "rows": "Within an image (threads share the rows of each image)"}

# ---- load + aggregate (median of the repeated runs) ----
df = pd.read_csv(bench_csv)
df["util"] = df.cpu_s / df.wall_s          # average number of cores kept busy
N = int(df.images.iloc[0])
seq = df[df.prog == "seq"]
seq_wall = seq.wall_s.median()
par = df[df.prog != "seq"].copy()
bad = par[par.checksum != seq.checksum.iloc[0]]
if len(bad): print(f"WARNING: {len(bad)} runs have a checksum that differs from sequential!")
g = (par.groupby(["prog", "gran", "mode", "threads"])
        .agg(wall=("wall_s", "median"), wall_min=("wall_s", "min"), wall_max=("wall_s", "max"),
             cpu=("cpu_s", "median"), util=("util", "median"), runs=("wall_s", "count")).reset_index())
g["speedup"] = seq_wall / g.wall
g["efficiency"] = g.speedup / g.threads * 100
g["framework"] = g.prog.map({"pthread": "pthread", "openmp": "openmp"})
g.round(4).to_csv(f"{OUT}/summary.csv", index=False)
threads = sorted(g.threads.unique())
print(f"{N} images | sequential median {seq_wall:.2f}s over {len(seq)} runs | cores seen by Python: {CORES}")

def legend_handles():
    h = [Line2D([0], [0], color=C[f], lw=2, label=f) for f in ("pthread", "openmp")]
    h += [Line2D([0], [0], color=INK2, lw=1.6, ls=MODE_STYLE[m][0], marker=MODE_STYLE[m][1], ms=5, label=m) for m in MODE_STYLE]
    return h

# ---- fig 1 & 2: speedup vs threads ----
for gran, name in (("images", "fig1_speedup_images"), ("rows", "fig2_speedup_rows")):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(threads, threads, color="#b8b7b0", lw=1.2, ls="-", zorder=1)
    ax.text(threads[-1], threads[-1], " ideal", color=INK2, va="center", fontsize=9)
    for fw in ("pthread", "openmp"):
        for m, (ls, mk) in MODE_STYLE.items():
            s = g[(g.prog == fw) & (g.gran == gran) & (g["mode"] == m)].sort_values("threads")
            ax.plot(s.threads, s.speedup, color=C[fw], ls=ls, marker=mk, ms=5, lw=1.8, mfc=C[fw], mec="white", mew=0.8)
    ax.axvline(CORES, color="#b8b7b0", lw=1, ls=":")
    ax.text(CORES, ax.get_ylim()[1] * 0.97, f" {CORES} logical cores", color=INK2, fontsize=9, va="top")
    ax.set_xscale("log", base=2); ax.set_xticks(threads); ax.set_xticklabels(threads)
    ax.set_xlabel("Number of threads"); ax.set_ylabel("Speedup  (sequential time ÷ parallel time)")
    ax.set_title(GRAN_TITLE[gran], loc="left", fontsize=11, color=INK)
    ax.legend(handles=legend_handles(), ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", dpi=200); plt.close(fig)

# ---- fig 3: sir's table as bars (run time at T = cores) ----
Tsel = CORES if CORES in threads else max(threads)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
md = []
for ax, gran in zip(axes, ("images", "rows")):
    x = np.arange(3); w = 0.36
    for k, fw in enumerate(("pthread", "openmp")):
        vals = [g[(g.prog == fw) & (g.gran == gran) & (g["mode"] == m) & (g.threads == Tsel)].wall.iloc[0] for m in MODE_STYLE]
        bars = ax.bar(x + (k - 0.5) * w, vals, w - 0.04, color=C[fw], label=fw, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.axhline(seq_wall, color=INK2, lw=1.2, ls="--", zorder=2)
    ax.text(-0.45, seq_wall, "sequential run", ha="left", va="bottom", fontsize=8, color=INK2)
    ax.set_ylim(0, seq_wall * 1.12)
    ax.set_xticks(x); ax.set_xticklabels(["Simple (T1)", "Mutex (T2)", "Combine (T3)"])
    ax.set_title(f"{'Across images' if gran == 'images' else 'Within an image'}", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    # markdown table for the report
    md.append(f"**Granularity: {gran}**, {Tsel} threads, {N} images, median wall time in seconds (sequential = {seq_wall:.2f} s)\n")
    md.append("| | Simple (T1) | Mutex (T2) | Combine (T3) |\n|---|---|---|---|")
    for fw, lab in (("pthread", "pthread"), ("openmp", "OpenMP")):
        row = [g[(g.prog == fw) & (g.gran == gran) & (g["mode"] == m) & (g.threads == Tsel)].wall.iloc[0] for m in MODE_STYLE]
        md.append(f"| {lab} | " + " | ".join(f"{v:.2f}" for v in row) + " |")
    md.append("")
axes[0].set_ylabel(f"Run time, seconds  (lower is better, {Tsel} threads)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{OUT}/fig3_sir_table.png", dpi=200); plt.close(fig)
open(f"{OUT}/sir_table.md", "w").write("\n".join(md))

# ---- fig 4: CPU core utilization = average number of cores kept busy (CPU time / run time) ----
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
cap = [min(t, CORES) for t in threads]
for ax, gran in zip(axes, ("images", "rows")):
    ax.plot(threads, cap, color="#b8b7b0", lw=1.2, zorder=1)
    for fw in ("pthread", "openmp"):
        s_ = g[(g.prog == fw) & (g.gran == gran)].groupby("threads").util.median().reindex(threads)
        ax.plot(threads, s_.values, color=C[fw], marker="o", ms=5, lw=1.8, mec="white", mew=0.8, label=fw)
    ax.text(threads[-1], cap[-1], " max", color=INK2, va="center", fontsize=9)
    ax.set_xscale("log", base=2); ax.set_xticks(threads); ax.set_xticklabels(threads)
    ax.set_xlabel("Number of threads")
    ax.set_title("Across images" if gran == "images" else "Within an image", loc="left", fontsize=11)
axes[0].set_ylabel("Cores kept busy on average  (CPU time ÷ run time)")
axes[0].legend(frameon=False, loc="upper left", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_utilization.png", dpi=200); plt.close(fig)

# ---- fig 5: thread-creation overhead ----
if os.path.exists(over_csv):
    o = pd.read_csv(over_csv)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for fw, lab in (("pthread", "pthread: create + join a team"), ("openmp", "OpenMP: empty parallel region")):
        s = o[o.framework == fw].sort_values("threads")
        ax.plot(s.threads, s.per_team_us, color=C[fw], marker="o", ms=5, lw=1.8, mec="white", mew=0.8, label=lab)
    ax.set_yscale("log"); ax.set_xscale("log", base=2); ax.set_xticks(sorted(o.threads.unique())); ax.set_xticklabels(sorted(o.threads.unique()))
    ax.set_xlabel("Number of threads"); ax.set_ylabel("Time per team, microseconds (log scale)")
    ax.set_title("Thread start-up overhead (no real work)", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig5_overhead.png", dpi=200); plt.close(fig)

# ---- plain-text findings to help you write the analysis ----
print(f"\n=== at {Tsel} threads (median of {int(g.runs.min())}+ runs) ===")
for gran in ("images", "rows"):
    s = g[(g.gran == gran) & (g.threads == Tsel)].sort_values("wall")
    print(f"\ngranularity = {gran}   (fastest first)")
    for _, r in s.iterrows():
        print(f"  {r.prog:8s} {r['mode']:8s} wall={r.wall:6.2f}s  speedup={r.speedup:4.2f}x  efficiency={r.efficiency:4.0f}%  cores-busy={r.util:3.1f}")
print(f"\nbest overall: {g.sort_values('wall').iloc[0][['prog','gran','mode','threads','wall','speedup']].to_dict()}")
print(f"files written to {OUT}/: summary.csv sir_table.md fig1..fig5")
