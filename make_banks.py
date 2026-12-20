"""Check the board banks against their checksums, print their statistics, or regenerate them from their seeds.

    python make_banks.py --check                 # sha256 of every banks/*.npz against banks/SHA256SUMS, plus statistics
    python make_banks.py --regenerate test3 6    # rebuild test3_n6 into regenerated/ and compare with banks/

Banks (200 seeds per width for val/test2/test3; fewer boards survive the clearing filter at larger widths):
  train_n6   seeds 0..19,999                           training, stage 1
  train_n16  seeds 2e7 + 1e5*16 + k, k < 3,000         training, stage 2
  val_n{N}   seeds 3e7 + 1e5*N + k                     every choice: checkpoints, hyperparameters, play modes
  test2_n{N} seeds 4e7 + 1e5*N + k                     read once to choose the architecture, then retired
  test3_n{N} seeds 5e7 + 1e5*N + k                     final numbers (read once per experiment, chose nothing)
"""
import argparse
import hashlib
import os
import time
from multiprocessing import Pool

import numpy as np

from gridlock.boards import SEEDS, save, work

COUNT = {"train": {6: 20000, 16: 3000}}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--regenerate", nargs="+", metavar=("SPLIT", "N"), help="split and widths, e.g. test3 6 8")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if a.check:
        bad = 0
        for line in open("banks/SHA256SUMS"):
            h, f = line.split()
            ok = sha(f"banks/{f}") == h
            bad += not ok
            z = np.load(f"banks/{f}")
            print(f"{f:16s} {'ok' if ok else 'CHECKSUM MISMATCH'}  boards {len(z['lb']):6d}  cars/board "
                  f"{z['n_cars'].mean():6.1f}  lower bound per car {(z['lb'] / z['n_cars']).mean():5.2f}")
        print("all banks match their checksums" if not bad else f"{bad} banks do NOT match")
    if a.regenerate:
        split, sizes = a.regenerate[0], [int(x) for x in a.regenerate[1:]]
        os.makedirs("regenerated", exist_ok=True)
        with Pool(a.procs) as pool:
            for n in sizes:
                t0 = time.time()
                k = COUNT.get(split, {}).get(n, 200)
                recs = pool.map(work, [(n, SEEDS[split](n, i)) for i in range(k)], chunksize=2)
                out = f"regenerated/{split}_n{n}.npz"
                B, K = save(out, n, recs)
                same = os.path.exists(f"banks/{split}_n{n}.npz") and \
                    all(np.array_equal(np.load(out)[x], np.load(f"banks/{split}_n{n}.npz")[x]) for x in np.load(out).files)
                print(f"{out}: {B} boards kept of {k} ({time.time() - t0:.0f}s); "
                      f"{'identical to' if same else 'DIFFERS from'} banks/{split}_n{n}.npz")
