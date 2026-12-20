"""Quick checks that an installation reproduces the paper (about 1-2 minutes on a laptop CPU).

1. The JAX environment (used for training and evaluation) matches the reference rules in gridlock/game.py step by
   step on random boards of widths 6, 9, 12 and 16, and each car's readout lands on its own front cell.
2. Every bank matches its sha256 checksum.
3. The released quadtree network (seed 0) played greedily on the 200 held-out 6x6 boards gives the same cost on
   every board as the paper's run.
4. The Smith rule on the first 20 held-out 6x6 boards gives the same cost on every board as the paper's run.
"""
import hashlib
import json
import random

import numpy as np
import jax
import jax.numpy as jnp

from gridlock import checkpoints, smith_rule
from gridlock.boards import scaled_board
from gridlock.evaluation import evaluate_bank
from gridlock.game import BACK, EXITED, FWD, STAY
from gridlock.jax_env import Env
from gridlock.networks import make_net


def dynamics():
    rng = random.Random(0)
    for N in (6, 9, 12, 16):
        for trial in range(15):
            b = scaled_board(rng, N)
            K = len(b.cars) + 2                                  # two empty car slots, as in bank files
            env = Env(N, K)
            mv = jax.jit(env.move)
            inp = jax.jit(lambda st: env.inputs(st, 8 * N))
            st = {k: jnp.asarray([getattr(c, k) for c in b.cars] + [1, 1], jnp.int32) for k in ("line", "length", "d")}
            st["horiz"] = jnp.asarray([int(c.horiz) for c in b.cars] + [1, 1], jnp.int32)
            s = b.start
            for t in range(30):
                full = np.full(K, -1, np.int32)
                full[:len(s)] = [p if p != EXITED else -1 for p in s]
                jst = dict(st, pos=jnp.asarray(full), n=jnp.int32(len(s)), board=jnp.int32(0), t=jnp.int32(t),
                           cost=jnp.float32(0))
                X, rot, cell = [np.asarray(x) for x in inp(jst)]
                C = X.shape[-1]
                for i, pi in enumerate(s):                       # in its own rotation a car's front cell holds an
                    if pi != EXITED:                             # east-heading car with a front mark
                        q = cell[i]
                        assert X[rot[i]].reshape(-1, C)[q, 0] == 1 and X[rot[i]].reshape(-1, C)[q, 4] == 1, (N, i)
                a = [rng.choice((STAY, FWD, FWD, BACK)) for _ in s]
                ns, info = b.step(s, a)
                newpos, ev = mv(jst, jnp.asarray(a + [0, 0]))
                assert tuple(int(x) for x in np.asarray(newpos)[:len(s)]) == ns, (N, s, a, ns)
                assert int(ev["bump"].sum()) == sum(info["bumped"])
                s = ns
                if b.done(s):
                    break
    print("1. ok: JAX dynamics match the reference rules on 60 random boards (widths 6, 9, 12, 16)")


def banks():
    for line in open("banks/SHA256SUMS"):
        h, f = line.split()
        assert hashlib.sha256(open(f"banks/{f}", "rb").read()).hexdigest() == h, f
    print("2. ok: all banks match banks/SHA256SUMS")


def network():
    params, arch = checkpoints.load("checkpoints/tree_s0.npz")
    r = evaluate_bank(make_net(arch), params, "banks/test3_n6.npz", [0.0])["0.0"]
    ref = json.load(open("paper_results/test3/tree_s0.json"))["res"]["6"]["0.0"]
    same = int((np.array(r["per_board_cost"]) == np.array(ref["per_board_cost"])).sum())
    print(f"3. {'ok' if same == 200 else 'MISMATCH'}: quadtree seed 0, greedy, test3_n6: cost ratio {r['ratio_lb']:.4f} "
          f"(paper {ref['ratio_lb']:.4f}); {same} of 200 boards identical")


def rule():
    ref = json.load(open("paper_results/test3/smith_n6.json"))["per_board_cost"][0][:20]
    got = [smith_rule.work(("banks/test3_n6.npz", i, "smith", 0.0, i))["cost"] for i in range(20)]
    same = sum(x == y for x, y in zip(got, ref))
    print(f"4. {'ok' if same == 20 else 'MISMATCH'}: Smith rule, test3_n6, first 20 boards: {same} of 20 identical")


if __name__ == "__main__":
    dynamics()
    banks()
    network()
    rule()
