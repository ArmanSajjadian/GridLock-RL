#!/bin/bash
# Train the networks of record: 5 seeds x 2 architectures, stage 1 (6x6) then stage 2 (16x16), as in the paper.
# Measured on one GTX 1660 Ti (6 GB): about 32.5 min per quadtree seed and 148 min per convolutional seed (both stages).
# Optional: CONTINUE=1 also trains both networks for 150 more updates (Figure 5, updates 151-300; the paper reports
# these continued networks on validation boards only). On the GPU above the conv continuation took about 128 min per seed.
# Usage (from the repository root): bash scripts/train_all.sh [seeds, default "0 1 2 3 4"]
set -e
SEEDS=${1:-"0 1 2 3 4"}
VAL1=banks/val_n6.npz,banks/val_n16.npz
VAL2=banks/val_n16.npz,banks/val_n24.npz,banks/val_n32.npz
for k in $SEEDS; do
  for arch in tree conv; do
    python train.py --arch $arch --train banks/train_n6.npz --val $VAL1 --seed $k --out runs/${arch}_6x6_s$k
    python train.py --arch $arch --train banks/train_n16.npz --val $VAL2 --init runs/${arch}_6x6_s$k/final.npz \
      --grad_accum 8 --eval_first --seed $k --out runs/${arch}_s$k
  done
  if [ "${CONTINUE:-0}" = 1 ]; then   # fresh Adam state, seed 100 + k, evaluation every 30 updates
    python train.py --arch tree --train banks/train_n16.npz --val $VAL2 --init runs/tree_s$k/final.npz \
      --grad_accum 8 --eval_first --eval_every 30 --seed $((100 + k)) --out runs/tree300_s$k
    python train.py --arch conv --train banks/train_n16.npz --val $VAL2 --init runs/conv_s$k/final.npz \
      --grad_accum 8 --eval_first --eval_every 30 --seed $((100 + k)) --out runs/conv300_s$k
  fi
done
