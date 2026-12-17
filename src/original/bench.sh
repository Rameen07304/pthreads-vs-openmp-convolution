#!/bin/bash
# bench.sh - runs every program / mode / granularity / thread-count REPS times and logs every run to a CSV.
# usage:  ./bench.sh [IMAGES] [REPS] ["THREAD COUNTS"]      e.g.  ./bench.sh 1000 3 "1 2 4 8"
N=${1:-1000}; REPS=${2:-3}; THREADS=${3:-"1 2 4 8"}
OUT=results/bench_${N}.csv
mkdir -p results
echo "prog,mode,gran,threads,images,wall_s,cpu_s,checksum" > "$OUT"
NT=$(echo $THREADS | wc -w)
TOTAL=$(( REPS * (1 + 2*3*2*NT) ))
n=0
echo "running $TOTAL runs on $N images (REPS=$REPS, threads: $THREADS) -> $OUT"
for rep in $(seq 1 $REPS); do            # whole pass repeated REPS times, so slow drift (heat, background apps) hits everything equally
  ./seq --images $N --csv "$OUT" > /dev/null; n=$((n+1)); printf "\r%d/%d runs done" $n $TOTAL
  for g in images rows; do
    for m in simple mutex combine; do
      for t in $THREADS; do
        for p in pth omp; do
          ./$p --images $N --mode $m --gran $g --threads $t --csv "$OUT" > /dev/null
          n=$((n+1)); printf "\r%d/%d runs done" $n $TOTAL
        done
      done
    done
  done
done
echo; echo "saved $OUT"
