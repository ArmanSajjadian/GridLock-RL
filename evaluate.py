"""Evaluate a trained network on a bank split and write per-board results (JSON).

    python evaluate.py CHECKPOINT OUT.json --split test3 --sizes 6,8,10,12,16,20,24,32 --eps 0,0.05 [--passes 3]

eps = 0 is greedy play (one pass), eps = 0.05 is 5% action noise, eps = 1 is sampled play (see gridlock/evaluation.py).
Output: {"checkpoint": ..., "split": ..., "res": {N: {eps: {ratio_lb, success, failed_runs, ..., per_board_cost,
per_board_success}}}}, read by score.py and make_figures.py. --limit B reports only the first B boards of each bank,
with the same random keys as a full run, so the numbers equal the first B boards of the full run. Boards are played in
chunks (the whole bank up to 16x16), so --limit saves no time up to 16x16 and saves time only in whole chunks above.
"""
import argparse
import json
import time

from gridlock import checkpoints
from gridlock.evaluation import evaluate_bank
from gridlock.networks import make_net

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("checkpoint")
ap.add_argument("out")
ap.add_argument("--split", default="test3", help="bank split: val, test2 or test3 (banks/{split}_n{N}.npz)")
ap.add_argument("--sizes", default="6,8,10,12,16,20,24,32")
ap.add_argument("--eps", default="0,0.05", help="comma-separated noise levels")
ap.add_argument("--passes", type=int, default=3, help="plays per board for eps > 0")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

params, arch = checkpoints.load(a.checkpoint)
net = make_net(arch)
res = {}
for n in [int(x) for x in a.sizes.split(",")]:
    t0 = time.time()
    res[n] = evaluate_bank(net, params, f"banks/{a.split}_n{n}.npz", [float(e) for e in a.eps.split(",")],
                           passes=a.passes, limit=a.limit)
    for eps, r in res[n].items():
        print(f"{a.split}_n{n} eps={eps}: cost ratio {r['ratio_lb']:.4f} (board SE {r['ratio_lb_board_se']:.4f}) "
              f"success {r['success']:.4f} failed runs {r['failed_runs']} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(dict(checkpoint=a.checkpoint, split=a.split, res=res), open(a.out, "w"))
