#!/bin/bash
# Every held-out (test3) experiment of the paper, written to results/test3/ with the file names score.py and
# make_figures.py read. Evaluate the released checkpoints (default) or your own: CKPT=runs bash scripts/evaluate_test3.sh
# Times measured with the original scripts: networks about 6 min per quadtree seed and 4 min per convolutional seed on
# a GTX 1660 Ti (hours on a CPU); Smith rule and PIBT-style a few minutes on 4 CPU cores; LaCAM-style about 2 min on
# 4 cores (up to 60 s per board); the shield about 1.5 h for all 10 jobs, run 3 at a time on 3 CPU cores each.
# Failure kinds (Table 6) replay only the failed runs of `nets`, so run `nets` first; about as long again on a CPU.
# Usage (from the repository root): bash scripts/evaluate_test3.sh [part: nets|rules|planners|shield|failkinds|all]
set -e
PART=${1:-all}
SPLIT=${SPLIT:-test3}
R=${OUT:-results/$SPLIT}
SIZES=6,8,10,12,16,20,24,32
mkdir -p $R
ck() {  # checkpoint path for a network name (tree_s0, conv_s0)
  if [ "${CKPT:-checkpoints}" = checkpoints ]; then echo checkpoints/$1.npz; else echo $CKPT/$1/final.npz; fi
}
if [ $PART = nets ] || [ $PART = all ]; then
  for k in 0 1 2 3 4; do
    python evaluate.py $(ck tree_s$k) $R/tree_s$k.json --split $SPLIT --sizes $SIZES --eps 0,0.05 --passes 3
    python evaluate.py $(ck conv_s$k) $R/conv_s$k.json --split $SPLIT --sizes $SIZES --eps 0 --passes 3
  done
fi
for n in ${SIZES//,/ }; do
  B=banks/${SPLIT}_n$n.npz
  if [ $PART = rules ] || [ $PART = all ]; then
    python run_baseline.py smith $B $R/smith_n$n.json --passes 3
  fi
  if [ $PART = planners ] || [ $PART = all ]; then
    python run_baseline.py pibt $B $R/pibt_eps0_n$n.json --eps 0 --passes 1
    python run_baseline.py pibt $B $R/pibt_eps0.05_n$n.json --eps 0.05 --passes 3
    python run_baseline.py lacam $B $R/lacam_n$n.json --budget_s 60
  fi
done
if [ $PART = failkinds ] || [ $PART = all ]; then
  for k in 0 1 2 3 4; do
    python failure_kinds.py $(ck tree_s$k) $R/tree_s$k.json $R/failkinds_tree_s$k.json --split $SPLIT --eps 0,0.05
    python failure_kinds.py $(ck conv_s$k) $R/conv_s$k.json $R/failkinds_conv_s$k.json --split $SPLIT --eps 0
  done
fi
if [ $PART = shield ] || [ $PART = all ]; then
  for k in 0 1 2 3 4; do
    JAX_PLATFORMS=cpu python shield.py $(ck tree_s$k) $R/shield_tree_eps0.05_s$k.json --split $SPLIT --sizes $SIZES --eps 0.05 --passes 3
    JAX_PLATFORMS=cpu python shield.py $(ck tree_s$k) $R/shield_tree_greedy_s$k.json --split $SPLIT --sizes $SIZES --eps 0 --passes 1
  done
fi
