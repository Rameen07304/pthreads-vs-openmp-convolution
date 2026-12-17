"""analysis.py - all numbers and figures for the paper, computed from the raw result files.

Run from the repository root:   python3 analysis/analysis.py
inputs : results/revision/runs.csv, micro/*.csv, thread_logs.zip, crc_checks.zip, abtest.csv, baseline.csv
outputs: analysis/output/numbers.json (every number quoted in the paper), analysis/output/*.csv, analysis/output/fig_*.png
Needs: numpy, pandas, matplotlib
"""
import glob, json, os, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
R = "results/revision"; OUT = "analysis/output"; os.makedirs(OUT, exist_ok=True)
import zipfile
for z in ("thread_logs.zip", "crc_checks.zip"):                  # per-thread logs and CRC files are zipped in the repo
    if os.path.exists(f"{R}/{z}"): zipfile.ZipFile(f"{R}/{z}").extractall(R)
rng = np.random.default_rng(2026)
J = {}                                                     # every number used in the text

runs = pd.read_csv(f"{R}/runs.csv")
ab = pd.read_csv(f"{R}/abtest.csv")
base = pd.read_csv(f"{R}/baseline.csv")

# ------------------------------------------------------------------ helpers
def boot_median_ci(x, B=20000):
    x = np.asarray(x); idx = rng.integers(0, len(x), (B, len(x)))
    m = np.median(x[idx], axis=1); return np.percentile(m, [2.5, 97.5])
def boot_ratio_ci(a, b, B=20000):           # median(a)/median(b)
    a, b = np.asarray(a), np.asarray(b)
    ma = np.median(a[rng.integers(0, len(a), (B, len(a)))], axis=1)
    mb = np.median(b[rng.integers(0, len(b), (B, len(b)))], axis=1)
    return np.percentile(ma / mb, [2.5, 97.5])
PROG = {"pth": "pthread", "omp": "openmp"}

# ------------------------------------------------------------------ correctness
J["runs_total"] = int(len(runs))
ref = runs[runs.prog == "seq"].groupby("images").checksum.first()
par = runs[runs.checksum.notna() & runs.images.isin(ref.index)]
J["checksum_mismatches"] = int((par.checksum != par.images.map(ref)).sum())
J["checksums"] = {str(int(k)): int(v) for k, v in ref.items()}
v = runs[(runs.phase == "verify") & (runs.prog != "seq")]
J["crc_versions"] = int(len(v)); J["crc_ok"] = int((v.crc_ok == "yes").sum())
nt = runs[(runs.prog.isin(["pth", "omp"]))]
J["seen_mismatch"] = int((nt.seen != nt.threads).sum())

# ------------------------------------------------------------------ machine-state probe
pm = runs.probe_s.median(); J["probe_median_s"] = round(pm, 3)
runs["flag"] = runs.probe_s > 1.10 * pm
J["probe_flagged"] = int(runs.flag.sum())
J["probe_flagged_main"] = int(runs[runs.phase == "main"].flag.sum())

# ------------------------------------------------------------------ single-thread baselines (25k) and compiler effect
b = base.groupby(["version", "prog"]).wall_s
bmed = b.median(); J["base"] = {f"{k[0]}_{k[1]}": round(v, 2) for k, v in bmed.items()}
J["base_spread_pct"] = {f"{k[0]}_{k[1]}": round((g.max() - g.min()) / g.median() * 100, 1) for k, g in b}
T1 = {"pth": bmed[("kit", "pthread")], "omp": bmed[("kit", "openmp")]}
TBEST = min(bmed.values); J["T_best"] = round(TBEST, 2)
abm = ab.groupby(["version", "prog", "threads", "mode"]).wall_s.median()
J["ab"] = {f"{k[0]}_{k[1]}_{k[2]}": round(v, 2) for k, v in abm.items()}
J["ab_spread_max_pct"] = round(ab.groupby(["version", "prog", "threads"]).wall_s.apply(lambda g: (g.max() - g.min()) / g.median() * 100).max(), 1)
rows = []
for prog, thr, mode, lab in [("seq", 1, "-", "Sequential program"), ("pthread", 1, "simple", "pthreads, 1 thread"),
                             ("openmp", 1, "simple", "OpenMP, 1 thread"), ("pthread", 4, "mutex", "pthreads Mutex, 4 threads"),
                             ("openmp", 4, "simple", "OpenMP Simple, 4 threads")]:
    o, k = abm[("original", prog, thr, mode)], abm[("kit", prog, thr, mode)]
    a_o = ab[(ab.version == "original") & (ab.prog == prog) & (ab.threads == thr)].wall_s
    a_k = ab[(ab.version == "kit") & (ab.prog == prog) & (ab.threads == thr)].wall_s
    lo, hi = boot_ratio_ci(a_k, a_o)
    rows.append([lab, f"{o:.2f}", f"{k:.2f}", f"{(k/o-1)*100:+.1f}% [{(lo-1)*100:+.1f}, {(hi-1)*100:+.1f}]"])
J["tab_compiler"] = rows

# ------------------------------------------------------------------ main study: 25k, 5 repeats
m = runs[runs.phase == "main"].copy()
J["main_seq_kit_med"] = round(m[m.prog == "seq"].wall_s.median(), 2)
mp = m[m.prog != "seq"]
tab, pairs = [], []
for g in ["images", "rows"]:
    for mo in ["simple", "mutex", "combine"]:
        for t in [2, 4, 8]:
            row = {}
            for p in ["pth", "omp"]:
                x = mp[(mp.prog == p) & (mp.gran == g) & (mp["mode"] == mo) & (mp.threads == t)].wall_s
                xf = mp[(mp.prog == p) & (mp.gran == g) & (mp["mode"] == mo) & (mp.threads == t) & (~mp.flag)].wall_s
                med = x.median(); lo, hi = boot_median_ci(x)
                busy = (mp[(mp.prog == p) & (mp.gran == g) & (mp["mode"] == mo) & (mp.threads == t)].eval("cpu_s/wall_s")).median()
                row[p] = dict(med=med, lo=lo, hi=hi, S_self=T1[p] / med, S_best=TBEST / med, E=T1[p] / med / t,
                              spread=(x.max() - x.min()) / med * 100, med_noflag=xf.median(), n_noflag=len(xf), busy=busy, x=x.values)
            rlo, rhi = boot_ratio_ci(row["omp"]["x"], row["pth"]["x"])
            ratio = row["omp"]["med"] / row["pth"]["med"]
            verdict = "tie" if rlo <= 1 <= rhi else ("OpenMP faster" if rhi < 1 else "pthreads faster")
            pairs.append(dict(gran=g, mode=mo, threads=t, ratio=ratio, lo=rlo, hi=rhi, verdict=verdict))
            for p in ["pth", "omp"]:
                r = row[p]
                tab.append(dict(gran=g, mode=mo, threads=t, prog=p, **{k: v for k, v in r.items() if k != "x"}))
T = pd.DataFrame(tab); P = pd.DataFrame(pairs)
T.round(3).to_csv(f"{OUT}/main_25k.csv", index=False); P.round(3).to_csv(f"{OUT}/pairs_25k.csv", index=False)
J["main_spread_median_pct"] = round(T.spread.median(), 1); J["main_spread_max_pct"] = round(T.spread.max(), 1)
J["pairs_verdicts"] = P.verdict.value_counts().to_dict()
best = T.loc[T.med.idxmin()]; J["best"] = dict(prog=best.prog, gran=best.gran, mode=best["mode"], threads=int(best.threads), med=round(best.med, 2), S_best=round(best.S_best, 2), S_self=round(best.S_self, 2))
# flagged-run sensitivity: largest change in a median when probe-flagged runs are dropped
T["flag_change_pct"] = (T.med_noflag / T.med - 1) * 100
J["flag_change_max_pct"] = round(T.flag_change_pct.abs().max(), 1)
# table for paper at 4 threads + all-thread speedups
fwn = {"pth": "pthreads", "omp": "OpenMP"}
modn = {"simple": "Simple", "mutex": "Mutex", "combine": "Final-lock"}
t4 = []
for g in ["images", "rows"]:
    for mo in ["simple", "mutex", "combine"]:
        a = T[(T.gran == g) & (T["mode"] == mo) & (T.threads == 4)].set_index("prog")
        pr = P[(P.gran == g) & (P["mode"] == mo) & (P.threads == 4)].iloc[0]
        t4.append([f"{'Images' if g=='images' else 'Rows'} / {modn[mo]}",
                   f"{a.loc['pth','med']:.1f} [{a.loc['pth','lo']:.1f}, {a.loc['pth','hi']:.1f}]",
                   f"{a.loc['omp','med']:.1f} [{a.loc['omp','lo']:.1f}, {a.loc['omp','hi']:.1f}]",
                   f"{pr.ratio:.3f} [{pr.lo:.3f}, {pr.hi:.3f}]", pr.verdict])
J["tab_main4"] = t4
ts = []
for g in ["images", "rows"]:
    for mo in ["simple", "mutex", "combine"]:
        for p in ["pth", "omp"]:
            a = T[(T.gran == g) & (T["mode"] == mo) & (T.prog == p)].set_index("threads")
            ts.append([f"{fwn[p]} {'Images' if g=='images' else 'Rows'} / {modn[mo]}"] +
                      [f"{a.loc[t,'S_self']:.2f}" for t in (2, 4, 8)] + [f"{a.loc[4,'S_best']:.2f}", f"{a.loc[4,'busy']:.2f}"])
J["tab_speedups"] = ts
J["E4_range"] = [round(T[T.threads == 4].E.min() * 100, 1), round(T[T.threads == 4].E.max() * 100, 1)]
J["S4_self_range"] = [round(T[T.threads == 4].S_self.min(), 2), round(T[T.threads == 4].S_self.max(), 2)]
J["busy_images4"] = [round(T[(T.threads == 4) & (T.gran == "images")].busy.min(), 2), round(T[(T.threads == 4) & (T.gran == "images")].busy.max(), 2)]
J["busy_rows4_pth"] = [round(T[(T.threads == 4) & (T.gran == "rows") & (T.prog == "pth")].busy.min(), 2), round(T[(T.threads == 4) & (T.gran == "rows") & (T.prog == "pth")].busy.max(), 2)]
J["busy_rows4_omp"] = [round(T[(T.threads == 4) & (T.gran == "rows") & (T.prog == "omp")].busy.min(), 2), round(T[(T.threads == 4) & (T.gran == "rows") & (T.prog == "omp")].busy.max(), 2)]
J["T"] = {f"{r.prog}_{r.gran}_{r['mode']}_{r.threads}": round(r.med, 2) for _, r in T.iterrows()}
J["S_self"] = {f"{r.prog}_{r.gran}_{r['mode']}_{r.threads}": round(r.S_self, 2) for _, r in T.iterrows()}

# ------------------------------------------------------------------ micro-benchmarks
ov = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/micro/overhead_rep*.csv")]).groupby(["framework", "threads"]).median()
lk = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/micro/lockbench_rep*.csv")]).groupby(["kind", "threads"]).ns_per_op.median()
J["tab_overhead"] = [[n] + [f"{ov.loc[(fw, t), col]:.1f}" for t in (1, 2, 4, 8)] for n, fw, col in
                     [("pthreads, create + join a team", "pthread", "per_team_us"), ("OpenMP, re-enter a parallel region", "openmp", "per_team_us"),
                      ("pthreads, first call", "pthread", "first_call_us"), ("OpenMP, first call (pool built)", "openmp", "first_call_us")]]
kn = {"pthread_mutex_contended": "pthread mutex, shared", "pthread_mutex_uncontended": "pthread mutex, private",
      "omp_critical_contended": "OpenMP critical, shared", "omp_atomic_contended": "OpenMP atomic, shared"}
J["tab_locks"] = [[kn[k]] + [f"{lk.loc[(k, t)]:.1f}" for t in (1, 2, 4, 8)] for k in kn]
J["ov"] = {f"{k[0]}_{k[1]}": round(v, 2) for k, v in ov.per_team_us.items()}
J["lk"] = {f"{k[0]}_{k[1]}": round(v, 1) for k, v in lk.items()}

# ------------------------------------------------------------------ time model: predicted vs measured (25k)
N = 25000; model = []
for p in ["pth", "omp"]:
    for t in [4, 8]:
        peff = T1[p] / T[(T.prog == p) & (T.gran == "images") & (T["mode"] == "simple") & (T.threads == t)].med.iloc[0]
        create = ov.loc[("pthread" if p == "pth" else "openmp", t), "per_team_us"] * 1e-6
        lock = lk.loc[("pthread_mutex_contended" if p == "pth" else "omp_critical_contended", t)] * 1e-9
        for mo, nl in [("simple", 0), ("combine", t), ("mutex", 100 + t)]:
            comp = T1[p] / peff; tc = N * create; tl = N * nl * lock
            meas = T[(T.prog == p) & (T.gran == "rows") & (T["mode"] == mo) & (T.threads == t)].med.iloc[0]
            pred = comp + tc + tl
            model.append(dict(prog=p, threads=t, mode=mo, p_eff=peff, compute=comp, create=tc, locks=tl, pred=pred, meas=meas, resid=meas - pred, resid_pct=(meas / pred - 1) * 100))
M = pd.DataFrame(model); M.round(3).to_csv(f"{OUT}/time_model.csv", index=False)
J["tab_model"] = [[fwn[r.prog], str(r.threads), modn[r["mode"]], f"{r.p_eff:.2f}", f"{r.compute:.1f}", f"{r.create:.1f}", f"{r.locks:.2f}", f"{r.pred:.1f}", f"{r.meas:.1f}", f"{r.resid_pct:+.1f}%"] for _, r in M.iterrows()]
J["model"] = {f"{r.prog}_{r['mode']}_{r.threads}": dict(pred=round(r.pred, 1), meas=round(r.meas, 1), resid_pct=round(r.resid_pct, 1), create=round(r.create, 2), locks=round(r.locks, 3), p_eff=round(r.p_eff, 2)) for _, r in M.iterrows()}

# ------------------------------------------------------------------ diagnostics (10k)
dg = runs[runs.phase == "diag"]
J["diag_seq_med"] = round(dg[dg.prog == "seq"].wall_s.median(), 2)
D = dg[dg.prog != "seq"].groupby(["gran", "mode", "threads", "prog", "variant"]).wall_s.agg(["median", "min", "max", "count"]).reset_index()
D["spread"] = (D["max"] - D["min"]) / D["median"] * 100
D.round(3).to_csv(f"{OUT}/diag_10k.csv", index=False)
J["diag"] = {f"{r.prog}_{r.gran}_{r['mode']}_{r.threads}_{r.variant}": round(r["median"], 2) for _, r in D.iterrows()}
# thread logs: imbalance and placement
tl = []
for _, r in dg[dg.prog != "seq"].iterrows():
    f = f"{R}/tlog/{r.run_id}.csv"
    if not os.path.exists(f): continue
    t = pd.read_csv(f); cp = t[[f"cpu{i}" for i in range(4)]]
    core0 = cp[["cpu0", "cpu1"]].sum(axis=1) / cp.sum(axis=1)
    tl.append(dict(prog=r.prog, gran=r.gran, mode=r["mode"], threads=r.threads, variant=r.variant, wall=r.wall_s,
                   busy_sum=t.busy_s.sum(), imb=(t.busy_s.max() - t.busy_s.min()) / t.busy_s.mean() * 100,
                   stick=(cp.max(axis=1) / cp.sum(axis=1)).mean(), core0_min=core0.min(), core0_max=core0.max()))
TL = pd.DataFrame(tl).groupby(["gran", "mode", "threads", "prog", "variant"]).median().reset_index()
TL.round(3).to_csv(f"{OUT}/tlog_summary.csv", index=False)
J["tlog"] = {f"{r.prog}_{r.gran}_{r['mode']}_{r.threads}_{r.variant}": dict(busy_sum=round(r.busy_sum, 1), imb=round(r.imb, 1), stick=round(r.stick, 2), wall=round(r.wall, 2)) for _, r in TL.iterrows()}
dv = [("pth", "images", "simple", 4, "default", "pthreads, default"), ("pth", "images", "simple", 4, "pinned", "pthreads, pinned to CPUs 0–3"),
      ("omp", "images", "simple", 4, "default", "OpenMP, default"), ("omp", "images", "simple", 4, "bind_close_threads", "OpenMP, PROC_BIND=close, PLACES=threads"),
      ("omp", "images", "simple", 4, "bind_spread_cores", "OpenMP, PROC_BIND=spread, PLACES=cores"), ("omp", "images", "simple", 4, "wait_passive", "OpenMP, WAIT_POLICY=passive"),
      ("omp", "images", "simple", 4, "static1", "OpenMP, schedule(static,1)"), ("omp", "images", "simple", 4, "dynamic", "OpenMP, schedule(dynamic,1)"),
      ("pth", "rows", "mutex", 4, "default", "pthreads, Rows / Mutex"), ("omp", "rows", "mutex", 4, "default", "OpenMP, Rows / Mutex"),
      ("omp", "rows", "mutex", 4, "wait_passive", "OpenMP, Rows / Mutex, WAIT_POLICY=passive"), ("omp", "rows", "mutex", 4, "bind_close_threads", "OpenMP, Rows / Mutex, PROC_BIND=close")]
J["tab_diag"] = []
for p, g, mo, t, vv, lab in dv:
    d = D[(D.prog == p) & (D.gran == g) & (D["mode"] == mo) & (D.threads == t) & (D.variant == vv)].iloc[0]
    k = TL[(TL.prog == p) & (TL.gran == g) & (TL["mode"] == mo) & (TL.threads == t) & (TL.variant == vv)].iloc[0]
    J["tab_diag"].append([lab, f"{d['median']:.2f}", f"{d['min']:.2f}–{d['max']:.2f}", f"{k.imb:.1f}%", f"{k.busy_sum:.1f}"])
pool = []
for t in [4, 8]:
    for mo in (["simple", "combine", "mutex"] if t == 4 else ["simple"]):
        def g_(p, vv):
            s = D[(D.prog == p) & (D.gran == "rows") & (D["mode"] == mo) & (D.threads == t) & (D.variant == vv)]
            return s["median"].iloc[0] if len(s) else np.nan
        a, b_, c = g_("pth", "default"), g_("pth", "pool"), g_("omp", "default")
        pool.append([str(t), modn[mo], f"{a:.2f}", f"{b_:.2f}", f"{c:.2f}", f"{(a-b_):.2f}", f"{(a-b_)/(a-c)*100:.0f}%" if a - c > 0.5 else "—"])
J["tab_pool"] = pool
J["pool"] = {f"{r[0]}_{r[1]}": dict(team=float(r[2]), pool=float(r[3]), omp=float(r[4])) for r in pool}

# ------------------------------------------------------------------ data growth
gr = runs[runs.phase == "growth"]
best1 = TBEST / 25000                                                # best single-thread seconds per image
G = []
for n in [100, 1000, 5000, 10000]:
    for p, mo, g in [("pth", "mutex", "images"), ("omp", "mutex", "images"), ("pth", "simple", "rows"), ("omp", "simple", "rows")]:
        for t in [2, 4, 8]:
            x = gr[(gr.images == n) & (gr.prog == p) & (gr["mode"] == mo) & (gr.gran == g) & (gr.threads == t)].wall_s
            G.append(dict(N=n, prog=p, mode=mo, gran=g, threads=t, med=x.median(), ms_per_img=x.median() / n * 1000, spread=(x.max() - x.min()) / x.median() * 100, S_best=best1 * n / x.median()))
for p, mo, g in [("pth", "mutex", "images"), ("omp", "mutex", "images"), ("pth", "simple", "rows"), ("omp", "simple", "rows")]:
    for t in [2, 4, 8]:
        med = T[(T.prog == p) & (T["mode"] == mo) & (T.gran == g) & (T.threads == t)].med.iloc[0]
        G.append(dict(N=25000, prog=p, mode=mo, gran=g, threads=t, med=med, ms_per_img=med / 25000 * 1000, spread=T[(T.prog == p) & (T["mode"] == mo) & (T.gran == g) & (T.threads == t)].spread.iloc[0], S_best=TBEST / med))
G = pd.DataFrame(G); G.round(4).to_csv(f"{OUT}/growth.csv", index=False)
gs = gr[gr.prog == "seq"].groupby("images").wall_s.median()
J["growth_seq_ms"] = {str(int(k)): round(v / k * 1000, 2) for k, v in gs.items()}
J["tab_growth"] = []
for n in [100, 1000, 5000, 10000, 25000]:
    s = G[(G.N == n) & (G.threads == 4)].set_index(["prog", "gran"])
    J["tab_growth"].append([f"{n:,}", "5", f"{s.loc[('pth','images'),'ms_per_img']:.2f} ({s.loc[('pth','images'),'S_best']:.2f})",
                            f"{s.loc[('omp','images'),'ms_per_img']:.2f} ({s.loc[('omp','images'),'S_best']:.2f})",
                            f"{s.loc[('pth','rows'),'ms_per_img']:.2f} ({s.loc[('pth','rows'),'S_best']:.2f})",
                            f"{s.loc[('omp','rows'),'ms_per_img']:.2f} ({s.loc[('omp','rows'),'S_best']:.2f})",
                            f"{s.spread.max():.0f}%"])
J["growth_ms_range4"] = [round(G[G.threads == 4].ms_per_img.min(), 2), round(G[G.threads == 4].ms_per_img.max(), 2)]
J["growth_S_range4"] = [round(G[G.threads == 4].S_best.min(), 2), round(G[G.threads == 4].S_best.max(), 2)]
json.dump(J, open(f"{OUT}/numbers.json", "w"), indent=1, default=float)

# ================================================================== figures
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#191919", "#d9d9d9"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False, "savefig.dpi": 300})
COL = {"pth": BLUE, "omp": ORANGE}; LS = {"simple": "-", "mutex": "--", "combine": ":"}; MK = {"simple": "o", "mutex": "s", "combine": "^"}
# Fig: self-relative speedup with CI
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
for ax, g, title in zip(axs, ["images", "rows"], ["(a) Across images", "(b) Within an image"]):
    for p in ["pth", "omp"]:
        for mo in ["simple", "mutex", "combine"]:
            a = T[(T.prog == p) & (T.gran == g) & (T["mode"] == mo)].sort_values("threads")
            y = a.S_self.values; ylo = T1[p] / a.hi.values; yhi = T1[p] / a.lo.values
            x = np.array([2, 4, 8]) * (1 + (0.03 if p == "omp" else -0.03))
            ax.errorbar(x, y, yerr=[y - ylo, yhi - y], color=COL[p], ls=LS[mo], marker=MK[mo], ms=4, lw=1.4, capsize=2, label=f"{fwn[p]} {modn[mo]}")
    ax.axhline(2, color="#999999", lw=0.8, ls="-."); ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8]); ax.set_xticklabels(["2", "4", "8"])
    ax.set_title(title, fontsize=8.5); ax.set_xlabel("Threads (p)")
axs[0].set_ylabel("Speedup vs. own 1-thread run"); axs[0].set_ylim(1.0, 2.4)
axs[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_speedup.png"); plt.close(fig)
# Fig: compiler effect (A/B)
fig, ax = plt.subplots(figsize=(3.5, 2.4))
labs = ["Sequential", "pthreads\n1 thread", "OpenMP\n1 thread", "pthreads\nMutex 4t", "OpenMP\nSimple 4t"]
keys = [("seq", 1, "-"), ("pthread", 1, "simple"), ("openmp", 1, "simple"), ("pthread", 4, "mutex"), ("openmp", 4, "simple")]
x = np.arange(5)
for i, (v, c) in enumerate([("original", "#8c8c8c"), ("kit", "#257de0")]):
    vals = [abm[(v, *k)] / 2000 * 1000 for k in keys]
    ax.bar(x + (i - 0.5) * 0.38, vals, 0.36, color=c, label="original code" if v == "original" else "revision code")
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=6.5); ax.set_ylabel("ms per image (median of 5)")
ax.legend(fontsize=7, loc="upper right"); fig.tight_layout(); fig.savefig(f"{OUT}/fig_compiler.png"); plt.close(fig)
# Fig: cores busy at 4 threads
fig, ax = plt.subplots(figsize=(3.5, 2.4)); labels = []; xi = 0
for g in ["images", "rows"]:
    for mo in ["simple", "mutex", "combine"]:
        for i, p in enumerate(["pth", "omp"]):
            bval = T[(T.prog == p) & (T.gran == g) & (T["mode"] == mo) & (T.threads == 4)].busy.iloc[0]
            ax.bar(xi + i * 0.38, bval, 0.36, color=COL[p], label=fwn[p] if xi == 0 else None)
        labels.append(("img " if g == "images" else "row ") + modn[mo]); xi += 1
ax.set_xticks([i + 0.19 for i in range(6)]); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
ax.axhline(2, color="#999999", lw=0.8, ls="-."); ax.axhline(4, color="#999999", lw=0.8, ls=":")
ax.set_ylabel("Cores busy (CPU / wall)"); ax.set_ylim(0, 4.3); ax.legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_busy.png"); plt.close(fig)
# Fig: thread reuse (10k)
fig, ax = plt.subplots(figsize=(3.5, 2.4)); lab = []
for i, r in enumerate(pool):
    vals = [float(r[2]), float(r[3]), float(r[4])]
    for j, (v, c, n) in enumerate(zip(vals, ["#9cc2ef", BLUE, ORANGE], ["pthreads, new team per image", "pthreads, thread pool", "OpenMP"])):
        ax.bar(i + (j - 1) * 0.27, v, 0.25, color=c, label=n if i == 0 else None)
    lab.append(f"{r[1]}, {r[0]}t")
ax.set_xticks(range(len(pool))); ax.set_xticklabels(lab, fontsize=7); ax.set_ylabel("Wall time, 10,000 images (s)")
ax.set_ylim(0, 85); ax.legend(fontsize=6.5, loc="upper left"); fig.tight_layout(); fig.savefig(f"{OUT}/fig_pool.png"); plt.close(fig)
# Fig: model predicted vs measured
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for _, r in M.iterrows():
    ax.scatter(r.pred, r.meas, color=COL[r.prog], marker=MK[r["mode"]], s=28 if r.threads == 4 else 14, zorder=3)
lim = [M[["pred", "meas"]].min().min() * 0.95, M[["pred", "meas"]].max().max() * 1.05]
ax.plot(lim, lim, color="#999999", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Predicted by (7), s"); ax.set_ylabel("Measured median, s")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=COL[p], marker="o", ls="", label=fwn[p]) for p in COL] + [Line2D([], [], color="#666", marker=MK[m], ls="", label=modn[m]) for m in MK]
ax.legend(handles=h, fontsize=6.5, loc="upper left"); ax.text(lim[1], lim[0] + 2, "large marks: 4 threads\nsmall: 8 threads", ha="right", fontsize=6.5, color="#666")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_model.png"); plt.close(fig)
# Fig: growth
fig, ax = plt.subplots(figsize=(3.5, 2.4))
for p, mo, g in [("pth", "mutex", "images"), ("omp", "mutex", "images"), ("pth", "simple", "rows"), ("omp", "simple", "rows")]:
    a = G[(G.prog == p) & (G["mode"] == mo) & (G.gran == g) & (G.threads == 4)].sort_values("N")
    ax.plot(a.N, a.ms_per_img, color=COL[p], ls="-" if g == "images" else "--", marker=MK[mo], ms=4, lw=1.4, label=f"{fwn[p]} {modn[mo]}, {'images' if g=='images' else 'rows'}")
ax.axhline(TBEST / 25000 * 1000, color="#999999", lw=0.8, ls=":"); ax.text(110, TBEST / 25000 * 1000 + 0.15, "best 1-thread", fontsize=6.5, color="#666")
ax.set_xscale("log"); ax.set_ylim(0, 11.5); ax.set_xlabel("Images (log scale)"); ax.set_ylabel("ms per image, 4 threads")
ax.legend(fontsize=6, loc="lower right"); fig.tight_layout(); fig.savefig(f"{OUT}/fig_growth.png"); plt.close(fig)
print(json.dumps({k: J[k] for k in ["checksum_mismatches", "crc_ok", "crc_versions", "seen_mismatch", "probe_flagged", "probe_flagged_main", "base", "base_spread_pct", "T_best", "best", "pairs_verdicts", "main_spread_median_pct", "main_spread_max_pct", "flag_change_max_pct", "E4_range", "S4_self_range", "busy_images4", "busy_rows4_pth", "busy_rows4_omp", "growth_seq_ms", "growth_ms_range4", "growth_S_range4", "diag_seq_med", "ab_spread_max_pct"]}, indent=0, default=float))
