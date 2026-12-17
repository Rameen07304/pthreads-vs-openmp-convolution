#!/bin/bash
# abtest.sh - runs the ORIGINAL programs (./seq ./pth ./omp in this folder) and the KIT programs (kit/...)
# one after the other, 5 times, on 2,000 images, to check that both run at the same speed.
# usage (from ~/pdc_25k):  bash kit/abtest.sh
N=2000; OUT=results/kit/abtest.csv
echo "rep,version,prog,mode,gran,threads,wall_s,cpu_s,checksum" > $OUT
run() {   # version  binary  label-args...
  v=$1; b=$2; shift 2
  line=$($b --images $N "$@" | tail -1)
  w=$(echo "$line" | grep -o 'wall=[0-9.]*' | cut -d= -f2); c=$(echo "$line" | grep -o 'cpu=[0-9.]*' | cut -d= -f2)
  k=$(echo "$line" | grep -o 'checksum=[0-9]*' | cut -d= -f2); p=$(echo "$line" | cut -d' ' -f1)
  m=$(echo "$line" | grep -o 'mode=[a-z-]*' | cut -d= -f2); g=$(echo "$line" | grep -o 'gran=[a-z-]*' | cut -d= -f2); t=$(echo "$line" | grep -o 'threads=[0-9]*' | cut -d= -f2)
  echo "$rep,$v,$p,$m,$g,$t,$w,$c,$k" >> $OUT
  n=$((n+1)); printf "\r%d/100 runs done" $n
}
n=0
for rep in 1 2 3 4 5; do
  for first in original kit; do
    if [ $first = original ]; then a=original; b=kit; else a=kit; b=original; fi
    for v in $a $b; do
      if [ $v = original ]; then P=.; else P=kit; fi
      run $v $P/seq
      run $v $P/pth --mode simple --gran images --threads 1
      run $v $P/omp --mode simple --gran images --threads 1
      run $v $P/pth --mode mutex --gran images --threads 4
      run $v $P/omp --mode simple --gran images --threads 4
    done
  done
done
echo; echo "saved $OUT"
