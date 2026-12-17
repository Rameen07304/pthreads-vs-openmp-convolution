#!/usr/bin/env python3
"""runkit.py - runs the revision experiments, in random order, and logs every run plus the machine state.

Run it from the project folder (the one that contains data/images.bin), e.g.  cd ~/pdc_25k
    python3 kit/runkit.py night1     # main study: 25,000 images, 5 repeats, 2/4/8 threads   (~8-9 h)
    python3 kit/runkit.py night2     # checks + tests for the reviewer comments              (~4-5 h)
    python3 kit/runkit.py status     # how many runs are done and how long is left
    python3 kit/runkit.py pack       # put all results in one file on the Windows Desktop

Safe to stop (Ctrl+C) and start again: finished runs are skipped, the run that was cut is redone.
Everything is written to results/kit/.
"""
import csv, glob, os, random, re, shutil, subprocess, sys, time

KIT = os.path.dirname(os.path.abspath(__file__))
OUT = "results/kit"
PLAN, RUNS, ENV = f"{OUT}/plan.csv", f"{OUT}/runs.csv", f"{OUT}/environment.txt"
SEED = 20261216
MODES, GRANS, THREADS = ["simple", "mutex", "combine"], ["images", "rows"], [2, 4, 8]
NIGHTS = {"night1": ["main"], "night2": ["verify", "micro", "diag", "growth"]}

# ----------------------------------------------------------------------------- plan
def cfg(phase, prog, images, mode="-", gran="-", threads=1, variant="default", args="", env=""):
    return dict(phase=phase, prog=prog, images=images, mode=mode, gran=gran, threads=threads,
                variant=variant, args=args, env=env)

def phase_main():
    c = [cfg("main", "seq", 25000)]
    c += [cfg("main", p, 25000, m, g, t) for p in ("pth", "omp") for g in GRANS for m in MODES for t in THREADS]
    return c, 5

def phase_diag():           # reviewer R3 (OpenMP vs pthreads gap), R7 (thread pool), with per-thread logs
    N, c = 10000, [cfg("diag", "seq", 10000)]
    B, P = "OMP_PROC_BIND=close;OMP_PLACES=threads", "OMP_WAIT_POLICY=passive"
    c += [cfg("diag", "pth", N, "simple", "images", 4),
          cfg("diag", "pth", N, "simple", "images", 4, "pinned", "--pin 1"),
          cfg("diag", "omp", N, "simple", "images", 4),
          cfg("diag", "omp", N, "simple", "images", 4, "static1", "--sched static1"),
          cfg("diag", "omp", N, "simple", "images", 4, "dynamic", "--sched dynamic"),
          cfg("diag", "omp", N, "simple", "images", 4, "bind_close_threads", env=B),
          cfg("diag", "omp", N, "simple", "images", 4, "bind_spread_cores", env="OMP_PROC_BIND=spread;OMP_PLACES=cores"),
          cfg("diag", "omp", N, "simple", "images", 4, "wait_passive", env=P),
          cfg("diag", "pth", N, "combine", "images", 4),
          cfg("diag", "omp", N, "combine", "images", 4),
          cfg("diag", "omp", N, "combine", "images", 4, "wait_passive", env=P),
          cfg("diag", "omp", N, "combine", "images", 4, "bind_close_threads", env=B),
          cfg("diag", "pth", N, "mutex", "images", 4),
          cfg("diag", "omp", N, "mutex", "images", 4),
          cfg("diag", "pth", N, "mutex", "rows", 4),
          cfg("diag", "omp", N, "mutex", "rows", 4),
          cfg("diag", "omp", N, "mutex", "rows", 4, "wait_passive", env=P),
          cfg("diag", "omp", N, "mutex", "rows", 4, "bind_close_threads", env=B)]
    for m in MODES:
        c.append(cfg("diag", "pth", N, m, "rows", 4, "pool", "--pool 1"))
    for m in ("simple", "combine"):
        c += [cfg("diag", "pth", N, m, "rows", 4), cfg("diag", "omp", N, m, "rows", 4)]
    c += [cfg("diag", "pth", N, "simple", "rows", 8, "pool", "--pool 1"),
          cfg("diag", "pth", N, "simple", "rows", 8), cfg("diag", "omp", N, "simple", "rows", 8)]
    return c, 5

def phase_growth():         # reviewer R10: same image file, 5 repeats, 2/4/8 threads
    c = []
    for N in (100, 1000, 5000, 10000):
        c.append(cfg("growth", "seq", N))
        for p, m, g in (("pth", "mutex", "images"), ("omp", "mutex", "images"), ("pth", "simple", "rows"), ("omp", "simple", "rows")):
            c += [cfg("growth", p, N, m, g, t) for t in THREADS]
    return c, 5

def phase_verify():         # reviewer R9: per-image CRC32 of every version vs. sequential (not timed)
    N, c = 1000, [cfg("verify", "seq", 1000)]
    c += [cfg("verify", p, N, m, g, t) for p in ("pth", "omp") for g in GRANS for m in MODES for t in THREADS]
    c += [cfg("verify", "pth", N, m, "rows", t, "pool", "--pool 1") for m in MODES for t in THREADS]
    c += [cfg("verify", "pth", N, "simple", "images", 4, "pinned", "--pin 1")]
    c += [cfg("verify", "omp", N, m, "images", 4, s, f"--sched {s}") for m in ("simple", "combine") for s in ("static1", "dynamic")]
    return c, 1

def phase_micro():          # thread-creation and lock cost, 5 times each
    return [cfg("micro", "overhead", 0, variant="overhead"), cfg("micro", "lockbench", 0, variant="lockbench")], 5

def make_plan():
    rng = random.Random(SEED); rows = []
    for phase in (phase_main, phase_verify, phase_micro, phase_diag, phase_growth):
        configs, reps = phase()
        for rep in range(1, reps + 1):
            block = [dict(c, rep=rep) for c in configs]
            if block[0]["phase"] not in ("verify",):
                rng.shuffle(block)                                  # random order inside every repeat block
            if block[0]["phase"] == "verify":                       # sequential reference first
                block.sort(key=lambda r: r["prog"] != "seq")
            rows += block
    for i, r in enumerate(rows):
        r["run_id"] = f"{r['phase']}-{i:04d}"
    os.makedirs(OUT, exist_ok=True)
    with open(PLAN, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "phase", "rep", "prog", "mode", "gran", "threads", "images", "variant", "args", "env"])
        w.writeheader(); w.writerows(rows)
    return list(csv.DictReader(open(PLAN)))

def load_plan():
    if not os.path.exists(PLAN): return make_plan()
    return list(csv.DictReader(open(PLAN)))

# ----------------------------------------------------------------------------- machine state
def sh(cmd, timeout=20):
    try: return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception: return ""

_win = {"t": 0, "perf": "", "ac": ""}
def windows_state():
    """CPU performance % (above 100 = turbo, below = throttled) and AC power, read from Windows every 10 min."""
    if time.time() - _win["t"] < 600: return _win["perf"], _win["ac"]
    out = sh("powershell.exe -NoProfile -Command \"$p=(Get-Counter '\\Processor Information(_Total)\\% Processor Performance' "
             "-ErrorAction SilentlyContinue).CounterSamples[0].CookedValue; $b=(Get-CimInstance Win32_Battery).BatteryStatus; "
             "Write-Output ('{0},{1}' -f $p,$b)\"", timeout=30)
    perf, ac = "", ""
    if "," in out:
        p, b = out.splitlines()[-1].split(",")[:2]
        perf = f"{float(p):.0f}" if p.strip() else ""
        ac = {"1": "battery", "2": "ac"}.get(b.strip(), b.strip())
    _win.update(t=time.time(), perf=perf, ac=ac)
    return perf, ac

def machine_state():
    mhz = [float(x) for x in re.findall(r"cpu MHz\s*:\s*([\d.]+)", open("/proc/cpuinfo").read())]
    temps = []
    for z in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try: temps.append(int(open(z).read()) / 1000)
        except Exception: pass
    probe = ""
    out = sh(f"{KIT}/seq --images 30")
    m = re.search(r"wall=([\d.]+)s", out)
    if m: probe = m.group(1)
    perf, ac = windows_state()
    return dict(probe_s=probe, mhz=f"{sum(mhz)/len(mhz):.0f}" if mhz else "", temp_c=f"{max(temps):.0f}" if temps else "",
                loadavg=open("/proc/loadavg").read().split()[0], win_perf_pct=perf, power=ac)

def write_environment():
    if os.path.exists(ENV): return
    parts = [("date", "date"), ("uname", "uname -a"), ("nproc", "nproc"), ("lscpu", "lscpu"), ("cpu topology", "lscpu -e"),
             ("memory", "free -m"), ("compiler", "g++ --version | head -1"),
             ("windows power plan", "powershell.exe -NoProfile -Command powercfg /getactivescheme"),
             ("windows cpu", "powershell.exe -NoProfile -Command \"Get-CimInstance Win32_Processor | Format-List Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed\"")]
    with open(ENV, "w") as f:
        for title, cmd in parts: f.write(f"===== {title} =====\n{sh(cmd, 40)}\n\n")

# ----------------------------------------------------------------------------- running
FIELDS = ["run_id", "phase", "rep", "prog", "mode", "gran", "threads", "images", "variant", "wall_s", "cpu_s", "checksum",
          "seen", "crc_ok", "probe_s", "mhz", "temp_c", "loadavg", "win_perf_pct", "power", "start", "seconds_total"]

def done_ids():
    if not os.path.exists(RUNS): return set()
    return {r["run_id"] for r in csv.DictReader(open(RUNS))}

def append(row):
    new = not os.path.exists(RUNS)
    with open(RUNS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new: w.writeheader()
        w.writerow(row)

def compare_crc(path, ref):
    if not (os.path.exists(path) and os.path.exists(ref)): return ""
    return "yes" if open(path).read() == open(ref).read() else "NO"

def run_one(r):
    st = machine_state()
    env = dict(os.environ)
    for kv in filter(None, r["env"].split(";")):
        k, v = kv.split("="); env[k] = v
    t_start = time.time()
    row = dict(r, **st, start=time.strftime("%Y-%m-%d %H:%M:%S"))
    if r["prog"] in ("overhead", "lockbench"):
        os.makedirs(f"{OUT}/micro", exist_ok=True)
        arg = "2000" if r["prog"] == "overhead" else "1000000"
        subprocess.run([f"{KIT}/{r['prog']}", arg, f"{OUT}/micro/{r['prog']}_rep{r['rep']}.csv"], env=env, capture_output=True)
    else:
        cmd = [f"{KIT}/{r['prog']}", "--images", r["images"]]
        if r["prog"] != "seq":
            cmd += ["--mode", r["mode"], "--gran", r["gran"], "--threads", r["threads"]]
        cmd += r["args"].split()
        if r["phase"] == "diag":
            os.makedirs(f"{OUT}/tlog", exist_ok=True); cmd += ["--tlog", f"{OUT}/tlog/{r['run_id']}.csv"]
        if r["phase"] == "verify":
            os.makedirs(f"{OUT}/crc", exist_ok=True)
            crc = f"{OUT}/crc/seq_crc.csv" if r["prog"] == "seq" else f"{OUT}/crc/{r['run_id']}.csv"
            cmd += ["--crc", crc]
        out = subprocess.run(cmd, env=env, capture_output=True, text=True).stdout
        m = re.search(r"wall=([\d.]+)s cpu=([\d.]+)s .*checksum=(\d+) seen=(\d+)", out)
        if not m:
            print(f"\n!! run {r['run_id']} failed: {' '.join(cmd)}\n{out}"); return False
        row.update(wall_s=m.group(1), cpu_s=m.group(2), checksum=m.group(3), seen=m.group(4))
        if r["phase"] == "verify" and r["prog"] != "seq":
            row["crc_ok"] = compare_crc(crc, f"{OUT}/crc/seq_crc.csv")
            if row["crc_ok"] == "NO": print(f"\n!! CRC MISMATCH in {r['run_id']} ({r['prog']} {r['mode']} {r['gran']} {r['threads']})")
        if r["phase"] == "verify" and r["prog"] == "seq":
            res = subprocess.run([sys.executable, f"{KIT}/verify_numpy.py", "data/images.bin", crc, "20"], capture_output=True, text=True)
            open(f"{OUT}/crc/numpy_check.txt", "w").write(res.stdout + res.stderr)
        if int(row["seen"]) != int(r["threads"]) and r["prog"] != "seq":
            print(f"\n!! {r['run_id']}: asked for {r['threads']} threads but saw {row['seen']}")
    row["seconds_total"] = f"{time.time() - t_start:.1f}"
    append(row)
    return True

def check_checksums():
    ref = {}
    for r in csv.DictReader(open(RUNS)):
        if r["prog"] == "seq" and r["checksum"]: ref.setdefault(r["images"], r["checksum"])
    bad = [r["run_id"] for r in csv.DictReader(open(RUNS)) if r["checksum"] and r["images"] in ref and r["checksum"] != ref[r["images"]]]
    return bad

def run_night(name):
    if not os.path.exists("data/images.bin"):
        sys.exit("data/images.bin not found here. First type:  cd ~/pdc_25k")
    for b in ("seq", "pth", "omp", "overhead", "lockbench"):
        if not os.path.exists(f"{KIT}/{b}"): sys.exit(f"{KIT}/{b} is missing. First type:  bash kit/build.sh")
    plan = load_plan(); write_environment()
    perf, ac = windows_state()
    if ac == "battery":
        print("\n" + "!" * 70 + "\n  The laptop is running on BATTERY. Plug in the charger now.\n  Starting in 60 seconds...\n" + "!" * 70)
        time.sleep(60)
    todo = [r for r in plan if r["phase"] in NIGHTS[name] and r["run_id"] not in done_ids()]
    total = len([r for r in plan if r["phase"] in NIGHTS[name]])
    print(f"{name}: {total - len(todo)} of {total} runs already done, {len(todo)} to go. Results go to {RUNS}")
    t0 = time.time()
    for k, r in enumerate(todo, 1):
        run_one(r)
        el = time.time() - t0; eta = el / k * (len(todo) - k)
        print(f"\r[{name}] {total - len(todo) + k}/{total} done | last: {r['phase']} {r['prog']} {r['mode']} {r['gran']} "
              f"{r['threads']}t {r['variant']} | about {eta/3600:.1f} h left      ", end="", flush=True)
    bad = check_checksums()
    print(f"\n\n{name} finished. Checksum problems: {len(bad)} {bad[:5]}")
    print("Next:  python3 kit/runkit.py night2" if name == "night1" else "Next:  python3 kit/runkit.py pack   and upload the file")

def status():
    plan, done = load_plan(), done_ids()
    for night, phases in NIGHTS.items():
        for ph in phases:
            n = [r for r in plan if r["phase"] == ph]
            print(f"{night:7s} {ph:7s} {sum(r['run_id'] in done for r in n):4d} / {len(n)} runs done")
    if os.path.exists(RUNS):
        print("checksum problems:", check_checksums() or "none")

def pack():
    dest = "/mnt/c/Users/DELL/Desktop/kit_results.tar.gz"
    subprocess.run(["tar", "czf", dest, OUT]); print("saved", dest, "- upload this file")

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd in NIGHTS: run_night(cmd)
    elif cmd == "status": status()
    elif cmd == "pack": pack()
    elif cmd == "plan": print(len(load_plan()), "runs planned in", PLAN)
    else: print(__doc__)
