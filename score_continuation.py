"""Print the validation numbers of Section 5.5 about the networks continued to 300 updates.

    python score_continuation.py                     # reads paper_results/val_continuation and the training logs

Validation boards only: the paper reads no test set at 300 updates. "300" = a 150-update network trained 150 more
updates with a fresh optimizer state and seed 100 + k (scripts/train_all.sh with CONTINUE=1). All files are on the val
banks, one per training seed k:
    conv_s{k}.json, conv300_s{k}.json            convolutional network at 150 / 300 updates (k = 0-4); widths 16, 24,
                                                 32; "argmax" = greedy (one pass), "sample" = sampled (3 passes);
                                                 per-board costs in ["N"]["_per_board"][mode]["cost"] (pass mean)
    tree_s{k}.json, tree300_s{k}.json            the quadtree network, same layout (k = 0-9)
    *_eps_s{k}.json                              the same networks with 5% action noise (eps = 0.05), widths 24, 32
Seeds 0-4 are the networks of record; seeds 5-9 are a pre-registered replication of the quadtree continuation, whose
150-update networks were trained like the networks of record and evaluated in the same queue as their continuations.
The eps files have the layout of evaluate.py's output ("res" -> width -> eps); the other files come from the research
code's evaluation script, whose layout is described above. Cost ratio = cost / free-road lower bound.
"""
import json

import numpy as np

D = "paper_results/val_continuation"
S = range(5)


def lb(n):
    return np.load(f"banks/val_n{n}.npz")["lb"].astype(float)


def board_ratio(name, k, n, mode):
    """Per-board cost ratio of a conv_s / conv300_s file (greedy: mode 'argmax'; sampled: mode 'sample')."""
    return np.array(json.load(open(f"{D}/{name}_s{k}.json"))[str(n)]["_per_board"][mode]["cost"]) / lb(n)


def failed(name, k, n, mode):
    return sum(not x for x in json.load(open(f"{D}/{name}_s{k}.json"))[str(n)]["_per_board"][mode]["success"])


def eps_ratio(name, k, n):
    return json.load(open(f"{D}/{name}_eps_s{k}.json"))["res"][str(n)]["0.05"]["ratio_lb"]


def fmt(xs):
    return ", ".join(f"{x:+.4f}" for x in xs)


print("Convolutional network (claim C27), 300 minus 150 updates, same seed, same validation boards: per seed mean (board SE)")
for n in (32, 24, 16):
    for mode, label in (("argmax", "greedy"), ("sample", "sampled")):
        d = [board_ratio("conv300", k, n, mode) - board_ratio("conv", k, n, mode) for k in S]
        print(f"  {n}x{n} {label:7s}: " + ", ".join(f"{x.mean():+.4f} ({x.std(ddof=1) / np.sqrt(len(x)):.4f})" for x in d)
              + f"; mean {np.mean([x.mean() for x in d]):+.4f}; lower in {sum(x.mean() < 0 for x in d)} of 5")

print("\nGap: convolutional greedy minus quadtree with eps = 0.05, paired by training seed (positive: the tree costs less)")
for upd, conv, tree in ((300, "conv300", "tree300"), (150, "conv", "tree")):
    for n in (32, 24):
        g = [board_ratio(conv, k, n, "argmax").mean() - eps_ratio(tree, k, n) for k in S]
        print(f"  {upd} updates, {n}x{n}: {fmt(g)}; mean {np.mean(g):+.4f}; tree lower in {sum(x > 0 for x in g)} of 5")

print("\nMeans over seeds (cost ratio)")
for n in (32, 24):
    print(f"  {n}x{n}: conv greedy 150 {np.mean([board_ratio('conv', k, n, 'argmax').mean() for k in S]):.4f}, "
          f"300 {np.mean([board_ratio('conv300', k, n, 'argmax').mean() for k in S]):.4f} | "
          f"conv eps 150 {np.mean([eps_ratio('conv', k, n) for k in S]):.4f}, "
          f"300 {np.mean([eps_ratio('conv300', k, n) for k in S]):.4f} | "
          f"tree eps 150 {np.mean([eps_ratio('tree', k, n) for k in S]):.4f}, "
          f"300 {np.mean([eps_ratio('tree300', k, n) for k in S]):.4f}")


# ---- Quadtree continuation (claim C25): seeds 0-4, then the replication on seeds 5-9 ----------------------------------
print("\nQuadtree network, 300 minus 150 updates at 32x32, same seed, same validation boards: per seed mean (board SE)")
for seeds in (range(5), range(5, 10)):
    tag = f"seeds {seeds[0]}-{seeds[-1]}"
    for mode, label in (("argmax", "greedy"), ("sample", "sampled")):
        d = [board_ratio("tree300", k, 32, mode) - board_ratio("tree", k, 32, mode) for k in seeds]
        print(f"  {tag}, {label:7s}: " + ", ".join(f"{x.mean():+.4f} ({x.std(ddof=1) / np.sqrt(len(x)):.4f})" for x in d)
              + f"; mean {np.mean([x.mean() for x in d]):+.4f}; lower in {sum(x.mean() < 0 for x in d)} of 5")
    e = [eps_ratio("tree300", k, 32) - eps_ratio("tree", k, 32) for k in seeds]
    print(f"  {tag}, eps 0.05: {fmt(e)}; mean {np.mean(e):+.4f}; lower in {sum(x < 0 for x in e)} of 5")
f150 = sum(failed("tree", k, 32, "argmax") for k in range(10))
f300 = sum(failed("tree300", k, 32, "argmax") for k in range(10))
runs = sum(len(json.load(open(f"{D}/tree_s{k}.json"))["32"]["_per_board"]["argmax"]["success"]) for k in range(10))
print(f"  greedy failed runs at 32x32, seeds 0-9: {f150} at 150 updates -> {f300} at 300, of {runs} runs each")

# Flatness rule fixed before the continuation ran: change in the in-training sampled cost on the 32x32 validation boards
# from update 240 to 300 (continuation updates 90 -> 150). "Flat" (the card's word is "converged") if the mean change is
# within +-0.01 or the cost falls in 2 or fewer of 5 seeds; "still improving" if the mean change is <= -0.01 and it falls in
# at least 4 of 5; "worsening" if the mean change is >= +0.01; otherwise "unclear". As in the research scorers, the code
# tests "worsening" before "flat" and uses a strict |mean| < 0.01; neither choice changes a verdict on these data.
def last20(name):
    pts = {}
    for line in open(f"paper_results/training_logs/{name}.jsonl"):
        r = json.loads(line)
        if "banks/val_n32.npz" in r.get("eval", {}):
            pts[r["update"]] = r["eval"]["banks/val_n32.npz"]["sample"]["ratio_lb"]
    return pts[150] - pts[90]


print("\nIn-training sampled cost at 32x32, change over the last 20% of the continuation (updates 240 -> 300)")
for arch, seeds in (("tree300", range(5)), ("tree300", range(5, 10))):
    d = np.array([last20(f"{arch}_s{k}") for k in seeds])
    if d.mean() <= -0.01 and (d < 0).sum() >= 4:
        v = "still improving"
    elif d.mean() >= 0.01:
        v = "worsening"
    elif abs(d.mean()) < 0.01 or (d < 0).sum() <= 2:
        v = "flat"
    else:
        v = "unclear"
    print(f"  {arch}, seeds {seeds[0]}-{seeds[-1]}: {fmt(d)}; mean {d.mean():+.4f}; falls in {(d < 0).sum()} of 5 -> {v}")
