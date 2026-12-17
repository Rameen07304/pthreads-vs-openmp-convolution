# Revision kit: extra experiments for the reviewer comments

Everything runs on your laptop in Ubuntu (WSL2), from the project folder `~/pdc_25k`.
Your original programs and results are not touched: the kit builds its own copies in `kit/`
and writes only to `results/kit/`.

## What it does

| Part | Reviewer comment | Runs | Time |
|---|---|---|---|
| **night1 / main** | R2: 5 repeats instead of 2, random order, machine state logged | 25,000 images, all 36 versions at 2/4/8 threads + sequential, 5 times | about 8-9 h |
| night2 / verify | R9: per-image CRC32 of every version vs. sequential + NumPy check on 20 random images | 1,000 images, once | about 5 min |
| night2 / micro | R6, R7: thread-creation cost and lock cost (pthread mutex, OpenMP critical, atomic) | 5 times each | about 3 min |
| night2 / diag | R3: pinning, OMP_PROC_BIND / OMP_PLACES, OMP_WAIT_POLICY=passive, schedule(static,1) and (dynamic), per-thread busy time and CPU placement. R7: pthreads thread pool within an image | 10,000 images, 29 versions, 5 times | about 2.5 h |
| night2 / growth | R10: 100, 1,000, 5,000 and 10,000 images from the SAME image file, 5 repeats, 2/4/8 threads | 4 versions + sequential | about 1.7 h |

Before every run the kit records: a 30-image speed probe (shows heating or throttling), CPU MHz,
temperature if Linux can see it, system load, and every 10 minutes the Windows CPU performance %
and whether the laptop is on the charger.

## Changes to the programs (all off by default)

- `pth --pin 1` pins thread t to logical CPU t.
- `pth --gran rows --pool 1` creates the threads once and reuses them with two barriers per image.
- `omp --sched static1|dynamic` changes the OpenMP schedule (across images, Simple and Final-lock).
- `--tlog file` writes each thread's busy time, number of work units and which CPU it ran on.
- `--crc file` writes a CRC32 of every filtered image (verification runs only).
- Every program now prints `seen=` = the number of threads that actually ran.
- `lockbench` measures the cost of one lock operation.

With no extra options the programs do exactly what the originals did.
