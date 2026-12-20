"""Print the paper's held-out numbers from per-board result files (Table 1 and the held-out statements of the Results section).

    python score.py                                  # the paper's own outputs: paper_results/test3
    python score.py --dir results/test3              # your reproduction (file names as in scripts/evaluate_test3.sh)
    python score.py --dir paper_results/test2 --split test2

Definitions. Cost ratio of a board = its cost / its free-road lower bound, averaged over passes, then over boards.
Seed SD = standard deviation of the five per-seed means. Board SE = standard error over boards of one network's mean
(or of a paired difference). Extra time per car of a board = (cost - lower bound) / number of cars. Success = share
of board runs in which every car leaves within 16 N steps. Missing result files are skipped.
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--dir", default="paper_results/test3")
ap.add_argument("--split", default="test3")
a = ap.parse_args()
SIZES = [6, 8, 10, 12, 16, 20, 24, 32]
SEEDS = range(5)


def bank(n):
    z = np.load(f"banks/{a.split}_n{n}.npz")
    return z["lb"].astype(float), z["n_cars"].astype(float)


def load(name):
    p = f"{a.dir}/{name}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def net(name, k, n, eps):
    """(per-board cost [passes, B], per-board success [passes, B]) or None."""
    j = load(f"{name}_s{k}")
    r = j and j["res"].get(str(n))
    r = r if (r is None or "per_board_cost" in r) else r.get(eps)    # shield files hold one play mode per file
    return None if r is None else (np.array(r["per_board_cost"], float), np.array(r["per_board_success"], float))


def method(name):
    j = load(name)
    if j is None:
        return None
    if "per_board" in j:                                   # LaCAM: one plan per board
        return (np.array([[x["cost"] for x in j["per_board"]]], float),
                np.array([[x["success"] for x in j["per_board"]]], float))
    return np.array(j["per_board_cost"], float), np.array(j["per_board_success"], float)


def ratio(r, n):
    return (r[0] / bank(n)[0]).mean(0)                     # per-board cost ratio, passes averaged


def extra(r, n):
    lb, cars = bank(n)
    return ((r[0] - lb) / cars).mean(0)                     # per-board extra time per car


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def seeds(name, n, eps):
    rs = [net(name, k, n, eps) for k in SEEDS]
    return None if any(r is None for r in rs) else rs


print(f"Held-out cost ratio by board width ({a.split}; Table 1 of the paper for test3)")
print(f"{'Width':>5} {'Boards':>6} | {'Quadtree, eps=0.05':>19} | {'Conv, greedy':>15} | {'Smith rule':>15} | Tree ahead")
for n in SIZES:
    if not os.path.exists(f"banks/{a.split}_n{n}.npz"):
        continue
    t, c, s = seeds("tree", n, "0.05"), seeds("conv", n, "0.0"), method(f"smith_n{n}")
    tm = [ratio(r, n).mean() for r in t] if t else None
    cm = [ratio(r, n).mean() for r in c] if c else None
    cell = lambda m: f"{np.mean(m):.3f} ({np.std(m, ddof=1):.3f})" if m else "missing"
    sc = f"{ratio(s, n).mean():.3f} ({se(ratio(s, n)):.3f})" if s else "missing"
    ahead = sum(x < y for x, y in zip(tm, cm)) if (tm and cm) else "-"
    print(f"{n:>5} {len(bank(n)[0]):>6} | {cell(tm):>19} | {cell(cm):>15} | {sc:>15} | {ahead}")
print("(networks: mean over five training seeds, seed SD in brackets; Smith rule: board SE in brackets)")

print("\nPaired difference, quadtree eps=0.05 minus conv greedy (same seed, same boards), per seed: mean (board SE)")
for n in SIZES:
    t, c = seeds("tree", n, "0.05"), seeds("conv", n, "0.0")
    if t and c:
        d = [ratio(x, n) - ratio(y, n) for x, y in zip(t, c)]
        print(f"  N={n:>2}: " + ", ".join(f"{x.mean():+.3f} ({se(x):.3f})" for x in d))

print("\nFailed runs (a run fails if any car is still on the board at 16 N): failed / runs, pooled over seeds")
for label, name, eps in (("quadtree eps=0.05", "tree", "0.05"), ("quadtree greedy", "tree", "0.0"),
                         ("conv greedy", "conv", "0.0")):
    row = []
    for n in SIZES:
        rs = seeds(name, n, eps)
        if rs:
            f = sum(int((r[1] < 1).sum()) for r in rs)
            row.append(f"N={n}: {f}/{sum(r[1].size for r in rs)}")
    if row:
        print(f"  {label}: " + "; ".join(row))

print("\nExtra time per car (steps): mean over seeds [min-max]; slope 16->32 = log2(extra at 32 / extra at 16)")
for label, name, eps in (("quadtree eps=0.05", "tree", "0.05"), ("quadtree greedy", "tree", "0.0"),
                         ("conv greedy", "conv", "0.0")):
    ex = {n: [extra(r, n).mean() for r in seeds(name, n, eps)] for n in SIZES if seeds(name, n, eps)}
    if ex:
        print(f"  {label}: " + "  ".join(f"{n}: {np.mean(v):.2f} [{min(v):.1f}-{max(v):.1f}]" for n, v in ex.items()))
        if 16 in ex and 32 in ex:
            print(f"      slope per seed: " + ", ".join(f"{np.log2(x / y):.2f}" for x, y in zip(ex[32], ex[16])))
ex = {n: extra(method(f"smith_n{n}"), n).mean() for n in SIZES if method(f"smith_n{n}")}
if ex:
    print("  Smith rule: " + "  ".join(f"{n}: {v:.2f}" for n, v in ex.items()) +
          (f"\n      slope: {np.log2(ex[32] / ex[16]):.2f}" if 16 in ex and 32 in ex else ""))

print("\nSmith rule minus quadtree eps=0.05 (positive: the network is cheaper), per seed")
for n in SIZES:
    t, s = seeds("tree", n, "0.05"), method(f"smith_n{n}")
    if t and s:
        d = [ratio(s, n) - ratio(r, n) for r in t]
        print(f"  N={n:>2}: " + ", ".join(f"{x.mean():+.3f}" for x in d) + f"; network cheaper in {sum(x.mean() > 0 for x in d)} of 5")

print("\nOther methods: cost ratio, success")
for label, name in (("PIBT-style, eps=0", "pibt_eps0_n{}"),
                    ("PIBT-style, eps=0.05", "pibt_eps0.05_n{}"), ("LaCAM-style, 60 s", "lacam_n{}")):
    row = [(n, method(name.format(n))) for n in SIZES]
    row = [f"N={n}: {ratio(r, n).mean():.3f}, {r[1].mean():.3f}" for n, r in row if r is not None]
    if row:
        print(f"  {label}: " + "; ".join(row))
lac, smi = method("lacam_n32"), method("smith_n32")
if lac and smi:
    ok = lac[1][0] == 1
    d = ratio(lac, 32)[ok] - ratio(smi, 32)[ok]
    print(f"  LaCAM-style on the {ok.sum()} boards it solved at N=32: cost ratio {ratio(lac, 32)[ok].mean():.3f}, "
          f"{d.mean():+.3f} (board SE {se(d):.3f}) above the Smith rule")

print("\nShield (quadtree + Smith-rule shield) minus unshielded quadtree, same play mode, per seed (negative: shield helps)")
for label, sh, eps in (("eps=0.05", "shield_tree_eps0.05", "0.05"), ("greedy", "shield_tree_greedy", "0.0")):
    for n in SIZES:
        t, s = seeds("tree", n, eps), seeds(sh, n, eps)
        if t and s:
            d = [ratio(x, n) - ratio(y, n) for x, y in zip(s, t)]
            fails = sum(int((r[1] < 1).sum()) for r in s)
            print(f"  {label} N={n:>2}: shielded {np.mean([ratio(r, n).mean() for r in s]):.3f}; difference " +
                  ", ".join(f"{x.mean():+.3f}" for x in d) + f"; helps in {sum(x.mean() < 0 for x in d)} of 5; "
                  f"failed runs {fails}/{sum(r[1].size for r in s)}")


KINDS = ["persistent contest", "blocking cycle", "still progressing", "dithering", "frozen", "other"]
fk = {arch: [load(f"failkinds_{arch}_s{k}") for k in SEEDS] for arch in ("tree", "conv")}
if all(x is not None for v in fk.values() for x in v):
    print("\nFailure kinds (Table 6): failed runs over all widths and five seeds, labelled from the last quarter of each run")
    print(f"  {'network and play':24s} {'failed':>6s} " + " ".join(f"{c[:11]:>11s}" for c in KINDS))
    for arch, eps, label in (("tree", 0.0, "quadtree greedy"), ("tree", 0.05, "quadtree eps=0.05"),
                             ("conv", 0.0, "conv greedy")):
        f = [x for j in fk[arch] for x in j["failures"] if x["eps"] == eps]
        print(f"  {label:24s} {len(f):6d} " + " ".join(f"{sum(x['cls'] == c for x in f):11d}" for c in KINDS) +
              f"   (replays not reproducing the recorded run: {sum(not x['reproduced'] for x in f)})")
