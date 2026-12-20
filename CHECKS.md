# How this release was checked

The paper's numbers were produced by research scripts on a Linux machine with a GTX 1660 Ti GPU. This repository
restructures those scripts without changing their logic. The checks below ran this repository on a Mac (Apple
silicon, CPU only, the package versions in `requirements.txt`) on 19 December 2026 and compared the results with the
paper's own outputs in `paper_results/`, board by board.

## Held-out (test3) experiments, per board

A "board run" is one play of one board; it matches if its cost (car-steps) is exactly equal to the paper's.

| What was run | Boards | Board runs identical |
|---|---|---|
| `evaluate.py` conv seed 0, greedy, widths 6-16 (all boards) | 998 | 998 of 998 |
| same, width 20 (first 128 boards), 24 (first 88), 32 (first 50) | 266 | 265 of 266 |
| `evaluate.py` quadtree seed 0, greedy and ε = 0.05 (3 passes), widths 6 and 8 (all boards) | 398 | 1,592 of 1,592 |
| `evaluate.py` quadtree seed 1, greedy and ε = 0.05, width 32 (first 50 boards) | 50 | 200 of 200 |
| `run_baseline.py smith`, width 32, 3 passes | 192 | 576 of 576 |
| `run_baseline.py fixed`, width 16, 3 passes | 200 | 600 of 600 |
| `run_baseline.py pibt`, width 32 (ε = 0) and width 24 (ε = 0.05, 3 passes) | 390 | 786 of 786 |
| `run_baseline.py lacam`, width 12 | 200 | 200 of 200 |
| `shield.py` quadtree seed 0, ε = 0.05, width 8 (3 passes) and width 32 (first 64 boards, pass 1) | 262 | 658 of 658 |
| `shield.py` quadtree seed 3, greedy, width 16 (first 64 boards) | 64 | 64 of 64 |
| **Total (rows above)** | | **5,939 of 5,940** |

`failure_kinds.py` (added after the checks above) re-labelled the failed runs of quadtree seeds 0 and 2 at widths
6-12, both play modes: all 17 replays reproduced their recorded runs, and all 17 labels and recorded features equal
the paper's (kinds covered: frozen 9, persistent contest 2, still progressing 2, dithering 2, blocking cycle 0 among
these; the cycle rule was not exercised). `score.py` reproduces Table 6 from the paper's outputs.

`selftest.py` repeats two of these comparisons in about a minute (quadtree seed 0 greedy at width 6; the Smith rule
on the first 20 boards of width 6).

The one difference: board 64 of `test3_n24` under greedy play of conv seed 0 costs 1,979 here and 2,001 in the
paper. At step 9 of that episode one car's two best actions differ in logit by 5×10⁻⁷, so CPU and GPU rounding pick
different actions and the episodes diverge. Greedy play is exactly as sensitive to such near-ties on any hardware; the
effect on a bank's mean cost ratio is far below the board standard error.

## Training

`train.py` was run for a few updates next to the original training scripts with the same arguments, on the same CPU,
at a reduced batch (16 boards × 8 steps per update, minibatch 128): stage 1 quadtree (3 updates), stage 1
convolutional (3 updates), and stage 2 quadtree from a released stage-1 checkpoint with 8-way gradient accumulation and
the update-1 evaluation (2 updates). The final weights were bit-identical in all three cases, and so were the logged
in-training evaluations. The networks were not retrained at full length from this repository.

## Data and derived numbers

- All 26 banks match `banks/SHA256SUMS`, the checksums in the project's bank registry, and the copies on the training
  machine.
- `make_banks.py --regenerate` rebuilt `test3_n6`, `test3_n32` and `train_n16` from their seeds; every array is
  identical to the released file.
- `score.py` on `paper_results/test3` reproduces Table 1 and the other held-out numbers of the paper's Section 5
  (the paper's owner also checked Table 1 cell for cell against this script).
- The released checkpoints were converted from the original pickle files; every array is bit-identical, and the
  parameter counts are 160,452 (quadtree) and 275,332 (convolutional), as in the paper.

## Continued networks (Section 5.5, validation boards)

Convolutional continuation (claim C27):

- 30 files in `paper_results/val_continuation/` (`conv*`, `tree_eps_s{0-4}`, `tree300_eps_s{0-4}`) and `paper_results/training_logs/conv300_s*.jsonl` (5 files) are
  byte-for-byte copies of the research outputs; all 35 md5 sums were compared with the files on the GPU machine and
  match. They are renamed, not converted: `conv_s*` and `conv300_s*` keep the layout of the research code's
  evaluation script (described in `score_continuation.py`), which the release's `evaluate.py` does not write.
- `score_continuation.py` prints the same values as the research scorer of that experiment: gap 0.2477 at 32×32 and
  0.1561 at 24×24 (5 of 5), conv greedy +0.0369 (lower in 2 of 5), sampled −0.0557 (0.0072) and −0.1065 (0.0044) in
  seeds 3 and 4. The 150-update gap at 32×32 prints as 0.1918; the paper's 0.19 is the same quantity (0.19179),
  which reads as 1.8318 − 1.6401 = 0.1917 only because those printed means are rounded.
- Not checked: the conv continuation was not retrained with `train.py`; its command in `scripts/train_all.sh` mirrors the research run's
  settings (same as the 16×16 stage except initial weights, seed 100 + k and evaluation every 30 updates).
- `make_figures.py` draws Figure 5 with the continued runs of both networks; the plotted data are the same log files
  as the paper's figure script reads. The PNGs of Figures 1–4 are byte-identical to before this change; the PDFs differ
  only in their creation date.
- The `"run"` field inside these JSON files names the research runs: `b16_big_s{k}` and `b16c_big_s{k}` are the
  quadtree and convolutional networks of record (`tree_s{k}`, `conv_s{k}`), and `b16_big_cont_s{k}` and
  `b16c_big_cont_s{k}` their continuations (`tree300_s{k}`, `conv300_s{k}`). For seeds 5–9, `b16_big_s{k}` and
  `b16_big_cont_s{k}` are the replication's 150-update networks and their continuations.

Quadtree continuation (claim C25) and the continued checkpoints:
- 35 further files (30 JSON files and 5 training logs) are byte-for-byte copies of the research outputs, and their md5 sums match the GPU machine:
  - `paper_results/val_continuation/tree_s*`, `tree300_s*` (seeds 0–9);
  - `tree_eps_s*`, `tree300_eps_s*` (seeds 5–9);
  - `paper_results/training_logs/tree300_s{5-9}.jsonl`.
- `score_continuation.py` prints the same values as the two research scorers of the quadtree continuation:
  - greedy at 32×32, 300 minus 150 updates: −0.0473 (seeds 0–4) and −0.0366 (seeds 5–9), lower in 10 of 10;
  - greedy failed runs: 25 → 7 of 1,830;
  - sampled: −0.0164 (4 of 5) and −0.0006 (2 of 5);
  - ε = 0.05: −0.0189 and −0.0146 (4 of 5 each);
  - last-20% change: −0.0023 and +0.0019, both "flat". The research scorers call this "converged"; the paper and this release say "flat".
- `checkpoints/continued/` holds 10 networks converted from the research pickle files. Every array is bit-identical, with 160,452 and
  275,332 parameters, and the md5 sums of the pickle files match the GPU machine. `checkpoints/SHA256SUMS` covers all 30
  checkpoints.
- `evaluate.py --split val --sizes 16 --eps 0` on `continued/tree300_s0` and `continued/conv300_s0` (Mac CPU)
  reproduces the shipped greedy per-board costs on 199 of 199 boards each (cost ratios 1.7104 and 1.7968). Other
  seeds, widths and play modes of the continued networks were not re-run.

## Measured runtimes on the Mac CPU (8 cores, while other jobs shared it)

Greedy evaluation of the convolutional network: 200 boards of 16×16 in about 14 minutes; 50 boards of 32×32 in about
12 minutes. The quadtree network at 32×32, greedy plus ε = 0.05 with 3 passes, 50 boards: about 14 minutes. All
baselines and the shield checks above: under 2 minutes in total.

## Provenance

- The code was taken from the scripts that produced the paper's outputs: one training script for the 6×6 stage, a
  copy of its loop with gradient accumulation for the 16×16 stage (merged here into `train.py`, `--grad_accum`), an
  evaluation script with ε-noise (`gridlock/evaluation.py`), the Smith rule, the PIBT- and LaCAM-style planners, the
  shield, the scorer and the figure scripts. Changes: module-level option parsing and default-off ablation options were
  removed, the quadtree network was reduced to its default path (parameter names unchanged), files were split into a
  package, checkpoints were converted from pickle to `.npz`, and result files were renamed.
- The 6×6 stage of seeds 0–2 was trained with an earlier revision of the original training script (the later revision
  added ablation options that are off by default); its in-training evaluation was logged on a retired bank set, which
  does not affect training.
- The Smith rule and the shield were frozen, with recorded sha256 hashes beginning `cd6a66c3` and `e6c999c0`, before
  they saw validation boards. The released copies differ from those files only in comments, imports, names and option
  parsing, and reproduce their per-board results above.
