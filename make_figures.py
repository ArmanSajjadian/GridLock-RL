"""Draw the paper's figures from per-board result files and training logs (no rollouts).

    python make_figures.py                                   # from the paper's own outputs, into figures/
    python make_figures.py --dir results/test3 --logs runs   # from your reproduction (runs/{tree,conv}_s{k}/log.jsonl)

Figure 1: the game (a validation board and the ring motif). Figure 2: held-out cost ratio against board width, all
methods. Figure 3: held-out extra time per car against board width (log-log). Figure 4: held-out failed runs.
Figure 5: training curves of the networks of record (validation).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--dir", default="paper_results/test3", help="held-out result files (test3)")
ap.add_argument("--logs", default="paper_results/training_logs",
                help="training logs: either {name}.jsonl files or {name}/log.jsonl run directories")
ap.add_argument("--out", default="figures")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
S = [6, 8, 10, 12, 16, 20, 24, 32]
D = a.dir
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def jl(name):
    return json.load(open(f"{D}/{name}.json"))


def bank(n):
    z = np.load(f"banks/test3_n{n}.npz")
    return z["lb"].astype(float), z["n_cars"].astype(float)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}/{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", f"{a.out}/{name}.png")


# ---- Figure 1 ---------------------------------------------------------------------------------------------------
COL = {(0, 1): "#2a78d6", (0, -1): "#e8743b", (1, 0): "#1aa37a", (-1, 0): "#a05ad6"}  # E, W, S, N


def draw_car(ax, cells, h, label=None):
    rs = [r for r, c in cells]; cs = [c for r, c in cells]
    r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
    ax.add_patch(FancyBboxPatch((c0 + 0.1, r0 + 0.1), c1 - c0 + 0.8, r1 - r0 + 0.8,
                                boxstyle="round,pad=0,rounding_size=0.18", fc=COL[h], ec="black", lw=0.8, alpha=0.9))
    front = max(cells, key=lambda q: q[0] * h[0] + q[1] * h[1])          # arrow on the front cell, toward the exit
    ax.annotate("", xy=(front[1] + 0.5 + 0.32 * h[1], front[0] + 0.5 + 0.32 * h[0]),
                xytext=(front[1] + 0.5 - 0.25 * h[1], front[0] + 0.5 - 0.25 * h[0]),
                arrowprops=dict(arrowstyle="-|>", color="white", lw=2.0, mutation_scale=14))
    if label:
        back = min(cells, key=lambda q: q[0] * h[0] + q[1] * h[1])
        ax.text(back[1] + 0.5, back[0] + 0.5, label, ha="center", va="center", color="white", fontsize=11, weight="bold")


def grid(ax, n, title):
    for i in range(n + 1):
        ax.plot([0, n], [i, i], color="#cccccc", lw=0.6); ax.plot([i, i], [0, n], color="#cccccc", lw=0.6)
    ax.add_patch(Rectangle((0, 0), n, n, fill=False, ec="black", lw=1.6))
    ax.set_xlim(-0.6, n + 0.6); ax.set_ylim(n + 0.6, -0.6); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=11, loc="left")


def fig_board():
    b = np.load("banks/val_n8.npz"); k = 0; n = int(b["n"])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6), gridspec_kw=dict(width_ratios=[8, 4.6]))
    grid(axes[0], n, f"(a) An 8×8 board: {int(b['n_cars'][k])} cars, lower bound {int(b['lb'][k])} car-steps")
    for i in range(b["start"].shape[1]):
        s = int(b["start"][k, i])
        if s < 0:
            continue
        hz, ln, L, d = int(b["horiz"][k, i]), int(b["line"][k, i]), int(b["length"][k, i]), int(b["d"][k, i])
        draw_car(axes[0], [(ln, s + j) if hz else (s + j, ln) for j in range(L)], (0, d) if hz else (d, 0))
    grid(axes[1], 4, "(b) A ring: each car's next cell\nis held by the next car")
    for cells, h, lab in [([(2, 0), (2, 1)], (0, 1), "A"), ([(2, 2), (3, 2)], (-1, 0), "B"),
                          ([(1, 2), (1, 3)], (0, -1), "C"), ([(0, 1), (1, 1)], (1, 0), "D")]:
        draw_car(axes[1], cells, h, lab)
    axes[1].text(2, 4.45, "None can drive forward; one must back up.", ha="center", va="top", fontsize=9)
    fig.text(0.01, 0.01, "Colour = heading (blue east, orange west, green south, purple north); the arrow marks the front "
             "and points to the exit edge.\n(a) is board 0 of the 8×8 validation set; (b) is the ring motif the board "
             "generator plants.", fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig1_board")


# ---- Figure 2 ---------------------------------------------------------------------------------------------------
def nets(arch, eps):
    v = np.array([[jl(f"{arch}_s{k}")["res"][str(n)][eps]["ratio_lb"] for n in S] for k in range(5)])
    return v.mean(0), v.min(0), v.max(0)


def fig_cost():
    tree, tmin, tmax = nets("tree", "0.05")
    conv, cmin, cmax = nets("conv", "0.0")
    one = lambda f, key: np.array([jl(f.format(n))[key] for n in S])
    series = [("Quadtree, ε = 0.05 (5 seeds)", tree, (tmin, tmax), "#257de0", "o", None),
              ("Convolutional, greedy (5 seeds)", conv, (cmin, cmax), "#f47230", "s", None),
              ("Smith priority rule (hand-coded)", one("smith_n{}", "ratio_lb"), None, "#00b894", "D", "smith_n{}"),
              ("PIBT-style planner, ε = 0.05 (adapted)", one("pibt_eps0.05_n{}", "ratio_lb"), None, "#f2a600", "^",
               "pibt_eps0.05_n{}"),
              ("LaCAM-style search, first plan (adapted)", one("lacam_n{}", "ratio_lb"), None, "#ee7fac", "v",
               "lacam_n{}")]
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=200)
    for name, y, band, col, m, f in series:
        if f:
            ax.errorbar(S, y, yerr=one(f, "ratio_lb_board_se"), color=col, lw=0, elinewidth=1.2, capsize=2.5)
        else:
            ax.fill_between(S, band[0], band[1], color=col, alpha=0.18, linewidth=0)
        ax.plot(S, y, color=col, lw=2, marker=m, ms=6, mec="white", mew=1.5)
        ax.plot([], [], color=col, lw=2, marker=m, ms=6, label=name)
        dy = {"#f2a600": 5, "#ee7fac": -5}.get(col, 0)
        ax.annotate(f"{y[-1]:.2f}", (S[-1], y[-1]), xytext=(7, dy), textcoords="offset points", va="center",
                    fontsize=9, color="#333333")
    ax.set_xticks(S)
    ax.set_xlabel("Board width N (networks trained on N = 6, then N = 16)")
    ax.set_ylabel("Cost ÷ free-road lower bound (lower is better)")
    ax.axvspan(16.5, 33, color="#f2f2f2", zorder=0)
    ax.text(24.5, ax.get_ylim()[1] * 0.995, "larger than any training board", ha="center", va="top", fontsize=8.5,
            color="#666666")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_xlim(5, 34.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, handlelength=3)
    ax.set_title("Final held-out boards: cost against board width", fontsize=11, loc="left")
    fig.text(0.01, 0.01, "Bands: min–max over 5 training seeds. Error bars: ±1 board SE. Each point: mean over 192–200 "
             "boards.\nSmith rule at ε = 0 (3 passes); PIBT-style at ε = 0.05 (3 passes); PIBT-style without noise "
             "(2.80–5.24) is not drawn.\nUnfinished cars are charged the horizon. Baselines are our adaptations to "
             "lane-bound cars.", fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    save(fig, "fig2_cost_vs_width")


# ---- Figure 3 ---------------------------------------------------------------------------------------------------
def extra_per_car(costs, n):
    lb, cars = bank(n)
    return ((np.asarray(costs, float) - lb) / cars).mean(0).mean()


def fig_extra():
    d = {"tree": {n: [extra_per_car(jl(f"tree_s{k}")["res"][str(n)]["0.05"]["per_board_cost"], n) for k in range(5)]
                  for n in S},
         "conv": {n: [extra_per_car(jl(f"conv_s{k}")["res"][str(n)]["0.0"]["per_board_cost"], n) for k in range(5)]
                  for n in S},
         "smith": {n: [extra_per_car(jl(f"smith_n{n}")["per_board_cost"], n)] for n in S}}
    arms = [("tree", "Quadtree, ε = 0.05 (5 seeds)", "#2a78d6", "o"),
            ("conv", "Convolutional, greedy (5 seeds)", "#e8743b", "s"),
            ("smith", "Smith priority rule (hand-coded)", "#1aa37a", "D")]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axvspan(17, 34, color="#f0f0f0", zorder=0)
    ax.text(23.5, 2.75, "larger than any training board", ha="center", fontsize=9, color="#666666")
    for key, lab, col, m in arms:
        v = np.array([d[key][n] for n in S])            # [sizes, seeds]
        ax.plot(S, v.mean(1), marker=m, color=col, label=lab, lw=2, mec="white", zorder=3)
        if v.shape[1] > 1:
            ax.fill_between(S, v.min(1), v.max(1), color=col, alpha=0.2, lw=0, zorder=2)
        print(f"  extra time per car, {lab}: " + " ".join(f"{x:.2f}" for x in v.mean(1)))
    x = np.array([6, 32]); y16 = np.mean(d["tree"][16])      # guide: proportional to N through the tree's 16x16 point
    ax.plot(x, y16 * (x / 16.0), ls=":", color="#888888", lw=1)
    ax.text(7.0, y16 * 7.0 / 16 * 0.93, "∝ N", color="#888888", fontsize=9, ha="left", va="top")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(S); ax.set_xticklabels([str(n) for n in S]); ax.minorticks_off()
    yt = [3, 4, 5, 6, 8, 10, 13]; ax.set_yticks(yt); ax.set_yticklabels([str(t) for t in yt])
    ax.set_xlabel("Board width N (log scale; networks trained on N = 6, then N = 16)")
    ax.set_ylabel("Extra time per car, steps (log scale)")
    ax.set_title("Final held-out boards: extra time per car against board width", loc="left", fontsize=11)
    ax.grid(alpha=0.3, which="major")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.text(0.01, 0.005, "Extra time per car = (cost − free-road lower bound) / number of cars, averaged over passes and "
             "192–200 boards per size.\nBands: min–max over 5 training seeds. Dotted line: proportional to N through the "
             "quadtree's 16×16 point.", fontsize=7.5, color="#444444")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig3_extra_time_per_car")


# ---- Figure 4 ---------------------------------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fig_failures():
    boards = [len(bank(n)[0]) for n in S]

    def net(arch, eps):
        f = [sum(jl(f"{arch}_s{k}")["res"][str(n)][eps]["failed_runs"] for k in range(5)) for n in S]
        p = jl(f"{arch}_s0")["res"]["6"][eps]["passes"]
        return np.array(f), np.array([5 * p * b for b in boards])
    smith = np.array([int((np.array(jl(f"smith_n{n}")["per_board_success"]) < 1).any(0).sum()) for n in S])
    rows = [("Quadtree, greedy (5 seeds)", *net("tree", "0.0"), "#257de0", "o", "--"),
            ("Quadtree, ε = 0.05 (5 seeds × 3 passes)", *net("tree", "0.05"), "#257de0", "o", "-"),
            ("Convolutional, greedy (5 seeds)", *net("conv", "0.0"), "#f47230", "s", "-"),
            ("Smith priority rule (boards failing in any of 3 passes)", smith, np.array(boards), "#00b894", "D", "-")]
    fig, ax = plt.subplots(figsize=(7.2, 5.3), dpi=200)
    for j, (name, f, r, col, m, ls) in enumerate(rows):
        x = np.array(S) + (j - 1.5) * 0.35
        lo, hi = wilson(f, r)
        y = 100 * f / r
        ax.errorbar(x, y, yerr=[np.maximum(0, y - 100 * lo), np.maximum(0, 100 * hi - y)], color=col, lw=0,
                    elinewidth=1, capsize=2, alpha=0.8)
        ax.plot(x, y, color=col, lw=1, ls=ls, alpha=0.45)
        ax.plot(x, y, color=col, lw=0, marker=m, ms=6, mec="white", mew=1.2)
        ax.plot([], [], color=col, lw=2, ls=ls, marker=m, ms=6, label=name)
        print(f"  failed runs, {name}: " + " ".join(f"{a}/{b}" for a, b in zip(f, r)))
    ax.set_xticks(S)
    ax.set_xlabel("Board width N (networks trained on N = 6, then N = 16)")
    ax.set_ylabel("Failed board runs (%)")
    ax.axvspan(16.5, 33, color="#f2f2f2", zorder=0)
    ax.set_xlim(5, 33.5)
    ax.set_ylim(0, 3.2)
    ax.text(24.5, ax.get_ylim()[1] * 0.98, "larger than any training board", ha="center", va="top", fontsize=8.5,
            color="#666666")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, handlelength=3)
    ax.set_title("Final held-out boards: how often a run fails to clear the board", fontsize=11, loc="left")
    fig.text(0.01, 0.01, "A run fails if any car is still on the board at T = 16 N. Bars: 95% Wilson intervals on pooled "
             "runs, ignoring clustering by seed and board.\nCounts are small (0–16 per point). Points offset sideways.",
             fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    save(fig, "fig4_failures")


# ---- Figure 5 ---------------------------------------------------------------------------------------------------
def read_log(name):
    p = f"{a.logs}/{name}.jsonl"
    p = p if os.path.exists(p) else f"{a.logs}/{name}/log.jsonl"
    return [json.loads(line) for line in open(p)]


def fig_training():
    T, C, K, KC = "#2a78d6", "#e8743b", "#6aa6e8", "#f2b48c"
    val = lambda L, off: [(r["update"] + off, r["eval"]["banks/val_n32.npz"]["sample"]["ratio_lb"]) for r in L
                          if "banks/val_n32.npz" in r.get("eval", {})]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for k in range(5):
        runs = [(f"tree_s{k}", T, 0, "Quadtree"), (f"conv_s{k}", C, 0, "Convolutional"),
                (f"tree300_s{k}", K, 150, "Quadtree, continued"), (f"conv300_s{k}", KC, 150, "Convolutional, continued")]
        for name, col, off, lab in runs:
            try:
                L = read_log(name)
            except FileNotFoundError:
                continue
            x = np.asarray([r["train_ratio_lb"] for r in L], float)
            y = np.convolve(x, np.ones(10) / 10, mode="valid")
            a1.plot(np.arange(10, len(x) + 1) + off, y, color=col, lw=1, alpha=0.8, label=lab if k == 0 else None)
            v = val(L, off)
            a2.plot([u for u, _ in v], [r for _, r in v], marker="o", ms=3, color=col, lw=1, alpha=0.8,
                    label=lab if k == 0 else None)
    for ax in (a1, a2):
        ax.axvline(150, color="#999999", ls=":", lw=1); ax.set_xlabel("PPO update in the 16×16 stage")
        ax.grid(alpha=0.3)
    a1.set_ylabel("Cost ratio on 16×16 training boards\n(10-update moving average)")
    a1.set_title("(a) Training boards", loc="left", fontsize=10)
    a2.set_ylabel("Sampled cost ratio, 32×32 validation"); a2.set_title("(b) 32×32 validation boards", loc="left",
                                                                         fontsize=10)
    a2.set_ylim(1.55, 2.25); a1.legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, "Five training seeds per network (one line each). Dotted line: update 150, where the comparison "
             "of record stops; updates 151–300 are the continued runs of both networks.", fontsize=7, color="#444444")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig5_training")


for f in (fig_board, fig_cost, fig_extra, fig_failures, fig_training):
    try:
        f()
    except FileNotFoundError as e:
        print(f"skipped {f.__name__}: missing {e.filename}")
