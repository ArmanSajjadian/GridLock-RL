"""Run a non-learned method on every board of one bank and write per-board results (JSON). CPU only.

    python run_baseline.py smith banks/test3_n32.npz OUT.json --passes 3            # Smith priority rule
    python run_baseline.py fixed banks/test3_n32.npz OUT.json --passes 3            # fixed random-order rule
    python run_baseline.py pibt  banks/test3_n32.npz OUT.json --eps 0.05 --passes 3 # PIBT-style planner (adapted)
    python run_baseline.py lacam banks/test3_n32.npz OUT.json --budget_s 60         # LaCAM-style search (adapted)

Pass r of board i uses random seed 1,000,003 r + i (the Smith rule's tie-break rank, and noise if eps > 0); LaCAM uses
seed i and a wall-clock budget per board, so its timeouts, and therefore a few of its numbers, depend on the machine.
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from gridlock import lacam_lanes, pibt_lanes, smith_rule

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("method", choices=("smith", "fixed", "pibt", "lacam"))
    ap.add_argument("bank")
    ap.add_argument("out")
    ap.add_argument("--eps", type=float, default=0.0, help="per-car per-step probability of a uniformly random action")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--budget_s", type=float, default=60.0, help="LaCAM: seconds per board")
    ap.add_argument("--limit", type=int, default=0, help="only the first LIMIT boards")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    z = np.load(a.bank)
    B = len(z["n_cars"]) if not a.limit else min(a.limit, len(z["n_cars"]))
    t0 = time.time()
    with Pool(a.procs) as pool:
        if a.method == "lacam":
            res = pool.map(lacam_lanes.work, [(a.bank, i, i, a.budget_s) for i in range(B)], chunksize=1)
            succ = np.array([r["success"] for r in res], float)
            ratio = np.array([r["ratio"] for r in res])
            out = dict(bank=a.bank, method="lacam", budget_s=a.budget_s, boards=B, success=float(succ.mean()),
                       failed=int((succ < 1).sum()), timeouts=int(sum(r["timeout"] for r in res)),
                       ratio_lb=float(ratio.mean()),
                       ratio_lb_board_se=float(ratio.std(ddof=1) / np.sqrt(B)) if B > 1 else None,
                       per_board=[{k: r[k] for k in ("cost", "success", "steps", "nodes", "secs", "timeout")}
                                  for r in res])
        else:
            if a.method == "pibt":
                jobs = lambda r: [(a.bank, i, a.eps, 1_000_003 * r + i) for i in range(B)]
                work = pibt_lanes.work
            else:
                jobs = lambda r: [(a.bank, i, a.method, a.eps, 1_000_003 * r + i) for i in range(B)]
                work = smith_rule.work
            res = [pool.map(work, jobs(r), chunksize=4) for r in range(a.passes)]
            cost = np.array([[x["cost"] for x in p] for p in res])
            succ = np.array([[x["success"] for x in p] for p in res], float)
            ratio = np.array([[x["ratio"] for x in p] for p in res])
            out = dict(bank=a.bank, method=a.method, eps=a.eps, passes=a.passes, boards=B, success=float(succ.mean()),
                       failed_runs=int((succ < 1).sum()), ratio_lb=float(ratio.mean()),
                       ratio_lb_board_se=float(ratio.mean(0).std(ddof=1) / np.sqrt(B)) if B > 1 else None,
                       per_board_cost=cost.tolist(), per_board_success=succ.tolist())
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(a.out, "w"))
    print(a.method, a.bank, {k: v for k, v in out.items() if not k.startswith("per_board")}, flush=True)
