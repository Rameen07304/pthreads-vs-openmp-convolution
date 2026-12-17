#!/bin/bash
# baseline.sh - one-thread reference times on all 25,000 images, 5 repeats in random order:
#   original seq, kit seq, kit pthreads with 1 thread, kit OpenMP with 1 thread.
# usage (from ~/pdc_25k):  bash kit/baseline.sh        (about 1.5 hours)
OUT=results/kit/baseline.csv
echo "rep,version,prog,threads,wall_s,cpu_s,checksum" > $OUT
n=0
for rep in 1 2 3 4 5; do
  for job in $(printf "orig_seq\nkit_seq\nkit_pth1\nkit_omp1\n" | shuf); do
    case $job in
      orig_seq) v=original; cmd="./seq" ;;
      kit_seq)  v=kit; cmd="kit/seq" ;;
      kit_pth1) v=kit; cmd="kit/pth --mode simple --gran images --threads 1" ;;
      kit_omp1) v=kit; cmd="kit/omp --mode simple --gran images --threads 1" ;;
    esac
    line=$($cmd --images 25000 | tail -1)
    w=$(echo "$line" | grep -o 'wall=[0-9.]*' | cut -d= -f2); c=$(echo "$line" | grep -o 'cpu=[0-9.]*' | cut -d= -f2)
    k=$(echo "$line" | grep -o 'checksum=[0-9]*' | cut -d= -f2); p=$(echo "$line" | cut -d' ' -f1)
    echo "$rep,$v,$p,1,$w,$c,$k" >> $OUT
    n=$((n+1)); printf "\r%d/20 runs done" $n
  done
done
echo; echo "saved $OUT"
