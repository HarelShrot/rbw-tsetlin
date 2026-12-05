#!/usr/bin/env bash
# Runs the RbW grid in parallel, one process per configuration.
# Usage: ./run_rbw_grid.sh sanity|phase1|full  [jobs]
set -euo pipefail
cd "$(dirname "$0")"

STAGE=${1:-phase1}
JOBS=${2:-16}
RHOS="0.4 0.6 0.71 0.8 0.9 0.95 1"
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}   # seed 0 = the original runs (no suffix)

jobs() {
  case "$STAGE" in
    sanity)
      # rho=1 must match baseline for any P; legacy sigma_S run reproduces the old setup
      echo "--P 1 --rho 1 --s 4 --rot none"
      echo "--P 4 --rho 1 --s 4 --rot none"
      echo "--sigma_S 0.02 --s 4 --rot epoch"
      ;;
    phase1)
      for s in 4 7.5; do for rot in none 5000; do for rho in $RHOS; do
        echo "--P 1 --rho $rho --s $s --rot $rot"
      done; done; done
      ;;
    full)
      for s in 4 7.5; do for P in 1 4; do for rot in none epoch 10000 5000; do for rho in $RHOS; do
        echo "--P $P --rho $rho --s $s --rot $rot"
      done; done; done; done
      ;;
    seeds)
      # rho=0.71, s=4: baseline + P1/P4 x rot 5000/10000, three new seeds.
      # The existing seed-0 runs serve as a fourth seed.
      for seed in 1 2 3; do
        echo "--P 1 --rho 1 --s 4 --rot none --seed $seed"
        for P in 1 4; do for rot in 5000 10000; do
          echo "--P $P --rho 0.71 --s 4 --rot $rot --seed $seed"
        done; done
      done
      ;;
    priority)
      # s=7.5 follow-up: faster rotation and bigger pools, rho 0.71 and 0.8
      for seed in $SEEDS; do
        echo "--P 1 --rho 1 --s 7.5 --rot none --seed $seed"
        for rho in 0.71 0.8; do
          echo "--P 4 --rho $rho --s 7.5 --rot 1000 --seed $seed"
          echo "--P 4 --rho $rho --s 7.5 --rot 200 --seed $seed"
          echo "--P 8 --rho $rho --s 7.5 --rot 5000 --seed $seed"
          echo "--P 8 --rho $rho --s 7.5 --rot 1000 --seed $seed"
        done
      done
      ;;
    graphs)
      # full grid for plots, seed by seed: a complete grid for one seed is
      # finished before the next seed starts, so stopping early still leaves
      # complete grids. rho=1 is independent of P/rot, so one baseline per s.
      for seed in $SEEDS; do
        for s in 4 7.5; do
          echo "--P 1 --rho 1 --s $s --rot none --seed $seed"
          for P in 1 4 8; do for rot in 5000 10000 1000 200 epoch none; do
            for rho in 0.71 0.8 0.9 0.6 0.95 0.4; do
              echo "--P $P --rho $rho --s $s --rot $rot --seed $seed"
            done
          done; done
        done
      done
      ;;
    poolrand)
      # diagnostic: random pool cell per draw vs the chip-wide counter, P=4
      for seed in $SEEDS; do for s in 4 7.5; do for rot in 5000 1000; do
        echo "--P 4 --rho 0.71 --s $s --rot $rot --pool_mode random --seed $seed"
      done; done; done
      ;;
    next)
      { STAGE=priority jobs; STAGE=graphs jobs; } | awk '!seen[$0]++'
      ;;
    all)
      # sanity, then phase1, then the rest of full -- duplicates removed so no
      # two processes ever write the same results file
      { STAGE=sanity jobs; STAGE=phase1 jobs; STAGE=full jobs; } | awk '!seen[$0]++'
      ;;
    *) echo "unknown stage $STAGE" >&2; exit 1 ;;
  esac
}

mkdir -p results/logs
jobs | xargs -P "$JOBS" -I{} sh -c 'python3 rbw_grid.py {} > "results/logs/$(echo {} | tr " " "_").log" 2>&1'
