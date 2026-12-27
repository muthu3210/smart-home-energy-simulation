#!/bin/bash
# Usage: ./run_all.sh <results dir> <hourly dir> <weather dir>
# Runs every experiment of the paper in four parallel processes (about three hours on four CPU cores).
set -e
OUT=$1; HOURLY=$2; WEATHER=$3; mkdir -p "$OUT"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1
go(){ for p in 0 1 2 3; do python main.py "$HOURLY" "$WEATHER" "$OUT" $p 4 "$@" >> "$OUT/log_$p.txt" 2>&1 & done; wait; }
go fc                                             # forecasting, 3 seeds
go rl base 5                                      # scheduling, 5 seeds, plus the rules and MPC
for v in nopeak leaky tight mild late; do go rl $v 3; done   # robustness cases, 3 seeds
go short                                          # forecasting with 14, 28 and 56 days of data
python analyze.py "$OUT"
