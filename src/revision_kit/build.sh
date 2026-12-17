#!/bin/bash
# build.sh - compiles every program of the revision kit with the same flags as the original study.
set -e
cd "$(dirname "$0")"
g++ -O2 -std=c++17 -pthread seq.cpp -o seq
g++ -O2 -std=c++17 -pthread pth.cpp -o pth
g++ -O2 -std=c++17 -fopenmp omp.cpp -o omp
g++ -O2 -std=c++17 -pthread -fopenmp overhead.cpp -o overhead
g++ -O2 -std=c++17 -pthread -fopenmp lockbench.cpp -o lockbench
echo "built: seq pth omp overhead lockbench"
