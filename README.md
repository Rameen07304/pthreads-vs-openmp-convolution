# POSIX threads vs OpenMP for image convolution

A repeated-measures benchmark of **POSIX threads (pthreads)** and **OpenMP** for 5×5 Gaussian convolution of **25,000 grayscale images (500×500)** held in memory. It crosses:

- **framework:** pthreads or OpenMP
- **granularity:** whole images per thread, or the rows of each image shared by all threads
- **synchronization style:** *Simple* (private partial sums, no lock), *Mutex* (a lock for every work unit), or *Final-lock* (one lock per thread at the end; called `combine` in the code)

These run at 2, 4 and 8 threads, with five randomized repeats each, plus targeted experiments on thread placement, wait policy, scheduling, thread reuse and compiler effects.

## Main findings

| Finding | Evidence |
|---|---|
| Code generation, not the threading library, decided the first comparison. Unrelated code changes moved single-thread speed by −10% to +21%, and the original OpenMP build was 7.8% slower than pthreads **on one thread**. | `results/revision/abtest.csv`, `baseline.csv` |
| With matched single-thread baselines and five repeats, pthreads and OpenMP were statistically tied in **14 of 18** pairings. OpenMP was faster only when each image was split across threads. | `analysis/output/pairs_25k.csv` |
| Creating a pthreads team costs **333 µs** (4 threads) against **3 µs** to reuse an OpenMP team. A reusable pthreads **thread pool** closed **66–83%** of the within-image gap. | `results/revision/micro/`, `analysis/output/diag_10k.csv` |
| Thread pinning, `OMP_PROC_BIND`/`OMP_PLACES`, `OMP_WAIT_POLICY=passive`, `schedule(static,1)` and `schedule(dynamic,1)` changed run times by less than 2.3%. | `analysis/output/diag_10k.csv`, `tlog_summary.csv` |
| Lock cost was negligible (about 0.3 s per 25,000 images); chunked *Mutex* work instead took 9–28% longer to compute per thread. | `analysis/output/time_model.csv` |
| Best result: **1.98×** the fastest single-thread program, on a 2-core / 4-thread laptop. Run time grows in proportion to the number of images (100 to 25,000). | `analysis/output/main_25k.csv`, `growth.csv` |

All 651 benchmark runs reproduce the sequential checksum (`729159936977` for 25,000 images). Per-image CRC32 values of all 50 parallel versions match the sequential program, and an independent NumPy implementation matches on 20 random images.

## Repository layout

```
src/original/        the first version of the programs (used for the two-repeat runs)
src/revision_kit/    revised programs + experiment runner (same filter; optional pool, pinning,
                     schedule, per-thread log and CRC options, all off by default)
dataset/             Kaggle notebook that builds images.bin from the source dataset
results/original_two_repeat_runs/   first study: 2 repeats, original programs
results/revision/    revision study: runs.csv (651 runs), plan.csv, environment.txt,
                     micro/ (team and lock costs), thread_logs.zip, crc_checks.zip,
                     abtest.csv (original vs revised build), baseline.csv (1-thread times)
analysis/            analysis.py (all numbers and figures), output/ (tables, numbers.json)
figures/             figures and diagram sources (Mermaid)
```

## Reproducing the study

**1. Build the image file.** Run the public Kaggle notebook
[25,000-Image Grayscale Benchmark Set (500x500)](https://www.kaggle.com/code/ramfat/25-000-image-grayscale-benchmark-set-500x500)
(also in `dataset/`), which uses the MIT-licensed
[Huge Dataset of Images Super Resolution](https://www.kaggle.com/datasets/doobiusp/huge-dataset-of-images-super-resolution).
Then download `images.bin.gz`, unpack it and place it at `data/images.bin`. The file is 6.25 GB and is not stored in this repository.

**2. Build the programs** (Linux or WSL2, g++ with OpenMP):
```bash
bash src/revision_kit/build.sh
./src/revision_kit/seq --images 100     # expect checksum=2921334772
```

**3. Run the experiments** from the folder that contains `data/` (the runner expects `kit/`, so copy or link `src/revision_kit` to `kit`):
```bash
ln -s src/revision_kit kit
python3 kit/runkit.py night1     # main study, about 9-10 h
python3 kit/runkit.py night2     # checks, micro-benchmarks, diagnostics, data growth, about 4-5 h
bash kit/abtest.sh               # original vs revised build (needs the original binaries in ./)
bash kit/baseline.sh             # one-thread reference times, about 1.5 h
```
The runner is resumable: run the same command again after an interruption.

**4. Analyse:**
```bash
python3 analysis/analysis.py     # needs numpy, pandas, matplotlib
```
This regenerates every table and figure in `analysis/output/` from the raw CSV files.

## Platform used

Intel Core i5-6300U (2 cores, 4 hardware threads), 15.9 GB RAM, Windows 10 with Ubuntu in WSL2, g++ 15.2.0 at `-O2`. Full details are in `results/revision/environment.txt`. Results on machines with more physical cores may differ.

## Authors

Rameen Fatima, Halima Fahim, Dania Imran

## Licence

Code: MIT (see `LICENSE`). Source images: MIT licence of the Kaggle dataset owner (doobiusp).
