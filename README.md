# Gridlock: how the cost of a shared learned traffic policy grows with board size

Code, data and trained networks for the paper *How the cost of a shared learned traffic policy grows with board size:
a study in the game Gridlock* by Arman Sajjadian (University of California, Santa Barbara). The paper PDF will be
added to this repository soon. Everything needed to reproduce the paper's held-out results
is here: the game, the board sets, both networks, PPO training, evaluation, the hand-coded and planning baselines, the
scoring script and the figure script.

## The question in one paragraph

Many multi-agent systems are trained on small instances and run on large ones. Gridlock is a game built to measure
what that costs. Cars sit on an N×N grid, each confined to one row or column, and every car must drive off its own
edge of the board. All cars move at once; a move succeeds only into a cell that was empty at the start of the step;
two cars that claim the same empty cell both stay put; and some boards contain rings of cars that block each other,
so one must back away from its exit before anyone can leave. Every car runs the same neural network, trained with PPO
on one team reward, first on 6×6 boards and then on 16×16 boards. The team pays one unit per car per step on the
board. We score a policy against a per-board **free-road lower bound** (the time the cars would need if each were
alone) on held-out boards from 6×6 to 32×32, twice the largest training width.

![The game](figures/fig1_board.png)

## Main results (held-out test3 boards, five training seeds)

| Result | Number | Where |
|---|---|---|
| Quadtree network with 5% action noise: cost ratio (cost / lower bound) | 1.97 at 6×6 → 1.65 at 32×32 | Table 1, Fig. 2 |
| Same network: extra time each car loses to the others | 3.5 → 10.3 steps (×1.7 from 16×16 to 32×32) | Fig. 3 |
| Convolutional network (greedy), same training | 1.84 at 32×32; worse than the quadtree in 5 of 5 seeds at every width from 16×16 up on both held-out sets (from 12×12 up on test3) | Table 1 |
| Hand-coded Smith's-rule priority policy | 1.80 at 32×32 | Table 1 |
| Our adaptations of PIBT and LaCAM (multi-agent path-finding planners) | 2.75 and 2.73 at 32×32 | Fig. 2 |
| Quadtree network behind a Smith-rule shield | 1.61 at 32×32 (helps from 20×20 up, hurts at 6×6 and 8×8) | Section 5.3 |

What these results do not show: the best achievable cost beyond small boards is unknown, so this is the gap to a
lower bound, not to the optimum; all boards come from one generator at one density; the five seeds are one training
recipe, tuned on the quadtree network; and the architecture comparison is of these two networks under that recipe,
not of the two designs at their best. The limitations are listed in the paper's Conclusion (Section 6).

## Install

The paper's runs used the original research scripts with Python 3.14 and JAX 0.12.1 on Linux with an NVIDIA GTX
1660 Ti. This repository itself was tested on macOS arm64, CPU only (self-test, evaluation, baselines, shield, bank
regeneration and a few-update training check); it has not yet been run on a GPU.

```bash
pip install -r requirements.txt                  # CPU
pip install "jax[cuda12]==0.12.1"                # for an NVIDIA GPU (the setup the paper used; untested with this repo)
python selftest.py                               # about 1 minute; four checks, each should print "ok"
```

`selftest.py` checks that the JAX environment matches the reference rules step by step, that the banks match their
checksums, and that a released network and the Smith rule give the paper's per-board costs on the held-out 6×6 boards.
Run every command from the repository root.

## Reproducing the paper

Three levels, from seconds to days. Each command writes or reads files with the names `score.py` expects.

**1. Tables and figures from the paper's own per-board outputs (seconds).**

```bash
python score.py              # Table 1 and every held-out number in Section 5, from paper_results/test3
python make_figures.py       # Figures 1-5 into figures/
python score.py --dir paper_results/test2 --split test2    # the selection test set (architecture decision, Section 5.2)
python score_continuation.py # Section 5.5: both networks continued to 300 updates (validation boards)
```

**2. Re-run every held-out experiment with the released networks.** On a Mac CPU this reproduced the paper's
per-board costs (from the GPU) on all but one of 5,940 board runs checked (see [CHECKS.md](CHECKS.md)). Greedy play
can diverge where two actions' logits nearly tie, and the LaCAM-style search uses a wall-clock budget, so a board near
its 60 s limit can time out on a slower machine; either changes a mean by far less than its board standard error.

```bash
bash scripts/evaluate_test3.sh nets       # networks: about 6 min per quadtree seed on a GTX 1660 Ti; hours on a CPU
bash scripts/evaluate_test3.sh rules      # Smith rule: minutes on 4 CPU cores
bash scripts/evaluate_test3.sh planners   # PIBT- and LaCAM-style planners: a few minutes on 4 CPU cores
bash scripts/evaluate_test3.sh shield     # network + shield, CPU only: about 1.5 h for 10 jobs on 9 cores
bash scripts/evaluate_test3.sh failkinds  # label every failed run (after nets): about 3.5 h on 5 CPU cores
python score.py --dir results/test3 && python make_figures.py --dir results/test3 --out figures_repro
```

For a quicker partial check, `python evaluate.py CHECKPOINT OUT.json --sizes 32 --limit 50` plays only the first
boards of a bank with the same random keys as the full run. It saves time only above 16×16, where boards are played in
chunks; up to 16×16 the whole bank is one chunk.

| Paper result | Files | Expected |
|---|---|---|
| Table 1, Fig. 2 (Section 5.1) | `tree_s*`, `conv_s*`, `smith_n*` | 32×32: quadtree ε = 0.05 1.653 (seed SD 0.023), conv greedy 1.841, Smith 1.795 |
| Fig. 3, extra time per car and slope 16→32 (Section 5.1) | same | quadtree 6.02 → 10.27 steps, slopes 0.75–0.81 per seed; conv 6.63 → 13.23; Smith 7.34 → 12.52 |
| Fig. 4, failed runs (Section 5.2) | same | 32×32: quadtree greedy 8 of 960, ε = 0.05 8 of 2,880, conv greedy 3 of 960 |
| Planners, Table 2 (Section 5.3) | `pibt_*`, `lacam_*` | 32×32: PIBT-style success 0.422 (ε = 0) and 0.950 at cost 2.75 (ε = 0.05); LaCAM-style 0.995 at 2.73 |
| Shield (Section 5.3) | `shield_*` | 32×32: 1.607, no failed run in 2,880; helps in 5 of 5 seeds at 20, 24, 32 |
| Failure kinds, Table 6 (Section 5.4, Appendix A.4) | `failkinds_*` | failed runs (contest / cycle / progressing / dithering / frozen): quadtree greedy 54 (19/4/0/27/4), ε = 0.05 33 (7/6/4/6/10), conv greedy 17 (9/5/0/0/3) |
| Continued convolutional networks, validation boards only (Section 5.5; `score_continuation.py`) | `paper_results/val_continuation/` | conv greedy minus quadtree ε = 0.05, paired by seed: 0.248 at 32×32 (tree lower in 5 of 5; 0.192 at 150 updates) and 0.156 at 24×24; conv at 32×32, 300 minus 150 updates: greedy +0.037 (lower in 2 of 5 seeds), sampled −0.015 |
| Continued quadtree networks, validation boards only (Section 5.5; `score_continuation.py`) | same folder | quadtree at 32×32, 300 minus 150 updates: greedy −0.047 (seeds 0–4) and −0.037 (replication, seeds 5–9), lower in 10 of 10, greedy failed runs 25 → 7 of 1,830; sampled −0.016 (4 of 5) and −0.001 (2 of 5); ε = 0.05 −0.019 and −0.015 (4 of 5 each); last-20% change "flat" by the pre-set rule in both groups |
| Architecture decision on the selection test set (Section 5.2, Table 4 in Appendix A.2) | `paper_results/test2/` | 32×32: quadtree ε = 0.05 1.648 vs conv greedy 1.842, quadtree lower in 5 of 5 seeds; pooled success 0.9961 (11 of 2,850 runs failed) at 32×32 and 0.9993 at 24×24 |

**3. Retrain the networks.** `bash scripts/train_all.sh` trains five seeds of both networks, a 6×6 stage of 150 PPO
updates followed by a 16×16 stage of 150 updates (256 boards × 32 steps per update), as in the paper's Section 4.1 and Appendix A.1. On one GTX
1660 Ti this took about 32.5 minutes per quadtree seed and 148 minutes per convolutional seed. Then evaluate with
`CKPT=runs bash scripts/evaluate_test3.sh nets`, and draw Figure 5 with `python make_figures.py --logs runs --out figures_repro` (add `CONTINUE=1` to
`train_all.sh` for the continued runs of both networks, updates 151–300 of Figure 5).
Retrained networks are unlikely to be bit-identical to ours on other hardware (floating-point rounding differs,
and training amplifies it), so expect numbers within the seed spread of Table 1 rather than equal to it. We have not retrained the networks
from this repository at full length; see [CHECKS.md](CHECKS.md) for what was checked.

## Board sets: training, validation and test

Boards are drawn into fixed sets ("banks", `banks/*.npz`) with disjoint seed ranges; `banks/SHA256SUMS` holds their
checksums, and `python make_banks.py --regenerate test3 6` rebuilds any bank from its seeds and compares it with the
file (`python make_banks.py --check` prints checksums and statistics).

| Set | Widths | Boards per width | Used for |
|---|---|---|---|
| `train_n6`, `train_n16` | 6, 16 | 19,945 and 2,983 | training only |
| `val_n*` | 6–32 | 183–200 | every choice we made: checkpoints, hyperparameters, play mode (ε = 0.05), decisions between designs, and the in-training evaluation |
| `test2_n*` | 6–32 | 190–200 | the paper's *selection test set*: read once to choose the architecture, then retired to validation use |
| `test3_n*` | 6–32 | 192–200 | the paper's *final test set*: its final numbers; read once per experiment, and used to choose nothing |

Widths 20, 24 and 32 are larger than any training board. A board is kept only if a simple noisy policy can clear it,
so the hardest boards are missing from every set, most of all at 32×32 (8 of 200 dropped from test3).

## Repository layout

```
selftest.py          quick installation check (about 1 minute)
train.py             PPO training of one network (one stage)
evaluate.py          play a network on a bank split: greedy, ε-noise or sampled
run_baseline.py      Smith rule, PIBT-style and LaCAM-style planners on one bank (also a fixed-order rule,
                     which the paper reports on validation boards only)
shield.py            a network's actions passed through the Smith rule as a shield
failure_kinds.py     replay each failed run and label what went wrong (Table 6)
score.py             Table 1 and the paper's other held-out numbers, from result files
score_continuation.py  Section 5.5's validation numbers for the networks continued to 300 updates
make_figures.py      Figures 1-5
make_banks.py        check bank checksums, print bank statistics, regenerate banks from their seeds
scripts/             train_all.sh and evaluate_test3.sh: the paper's full runs
gridlock/            the package
  game.py            reference rules (pure Python), used by the board generator and the self-test
  boards.py          random board generator, lower bound, bank files and seed formulas
  jax_env.py         batched rules and the rotated network inputs in JAX
  networks.py        the quadtree U-Net and the convolutional network
  evaluation.py      greedy / ε / sampled play of a network on a bank
  checkpoints.py     load and save networks (.npz, no pickle)
  sim.py             pure-Python rules on bank boards, used by the non-learned methods
  smith_rule.py      the hand-coded Smith's-rule priority policy
  pibt_lanes.py      PIBT adapted to lane-bound cars
  lacam_lanes.py     LaCAM adapted to lane-bound cars
banks/               the registered board sets and their checksums (2 MB)
checkpoints/         the trained networks (25 MB; checksums in checkpoints/SHA256SUMS): tree_s{0-4}, conv_s{0-4}
                     (networks of record); stage1/ (after the 6x6 stage, to rerun only the 16x16 stage);
                     continued/ (tree300_s{0-4}, conv300_s{0-4}: continued to 300 updates, validation use only)
paper/               the paper (PDF, coming soon), CC BY 4.0
paper_results/       the paper's per-board outputs on test3 and test2, the validation results of the continued
                     networks (Section 5.5), and the training logs behind Figure 5
CHECKS.md            how this repository was checked against the paper's outputs
figures/             Figures 1-5 drawn from paper_results/
```

## Hardware and runtime

All training and evaluation for the paper ran on one desktop machine with an NVIDIA GTX 1660 Ti (6 GB) using JAX.
Training one network of record took about 32.5 minutes (quadtree) or 148 minutes (convolutional) for both stages.
The held-out read of all networks took about 1 hour 20 minutes on that GPU; the shield experiment about 1.5 hours on
9 CPU cores; the planners a few minutes on 4 cores. The 16×16 stage sums each gradient over 8 micro-batches
(`--grad_accum 8`) so that 256 boards per update fit in 6 GB; this gives the same gradient up to float rounding.

## What is not included

Apart from the failure kinds on the final test set (Table 6), the paper's Section 5.4 ("What explains the growth") analyses (deadlock counts, contest outcomes, ablations and gradient flow of
the quadtree's levels, and measurements of credit-assignment methods) were run on validation boards, mostly on earlier
networks trained only on 6×6 boards, with exploratory scripts. They are not needed for any held-out result and are not
part of this release. Everything Section 5.5 ("Training length", validation boards only) states can be checked: the release has the
continued networks, their per-board validation files (including the quadtree replication on seeds 5–9) and their
training logs; the paper reports no held-out result at 300 updates. The continued networks of seeds 5–9 and their
150-update starting points are not included. Earlier network variants (priority inputs, tied encoders, lowered roots, mixed-size
fine-tuning) and the earlier test set (`test_n*`, used for design decisions before validation sets existed) are also
left out.

## How this release was checked

The code was copied from the research scripts that produced the paper's numbers and restructured; the logic was not
changed. These checks were run on a Mac (CPU) against the paper's outputs, which came from the GPU machine:

- **Held-out experiments.** Networks (greedy, ε = 0.05), Smith and fixed-order rules, PIBT- and LaCAM-style planners
  and the shield, re-run on subsets of every kind of test3 run: 5,939 of 5,940 board runs give exactly the paper's
  cost. The exception is one greedy convolutional run on a 24×24 board where two action logits differ by 5×10⁻⁷, so
  CPU and GPU rounding choose differently. Details in [CHECKS.md](CHECKS.md).
- **Training.** A few updates of `train.py` (both stages, both networks, reduced batch) give bit-identical weights to
  the original training scripts run with the same arguments on the same CPU. Full-length retraining from this
  repository was not done.
- **Data.** All banks match their checksums, and regenerating three of them from their seeds gives identical arrays.

Provenance notes (which script revisions trained which networks, and the original files' hashes) are in CHECKS.md.

## Citation

```bibtex
@misc{sajjadian2026gridlock,
  title  = {How the cost of a shared learned traffic policy grows with board size: a study in the game Gridlock},
  author = {Sajjadian, Arman},
  year   = {2026},
  note   = {University of California, Santa Barbara. Code and paper: https://github.com/ArmanSajjadian/GridLock-RL}
}
```

## License

The code is under the MIT License ([LICENSE](LICENSE)). The paper, once added in `paper/`, will be under CC BY 4.0. The board sets, checkpoints and result files are released with the code
under MIT.
