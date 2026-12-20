"""A trained network's actions passed through the Smith rule as a collision and deadlock shield (Section 3.4).
CS-PIBT-style in spirit (Veerapaneni et al. 2024): the network proposes, a priority layer resolves conflicts. CPU only.

Per step, from the state at the start of the step:
1. The network proposes one action per car (argmax of its logits, or with probability eps a sample from them).
2. The Smith rule (gridlock/smith_rule.rule_actions, unchanged, smith priority) is run on the same state. Its deadlock
   planner may put cars into persistent yields (the cars in `mem`); those cars take the rule's action instead of the
   network's. The rule's own forward wishes for every other car are discarded.
3. Every other car takes the network's action. A proposed move into a cell occupied at the start of the step (or
   backwards off the board) is replaced by stay, which is what the environment would do with it anyway.
4. Contests: when several moving cars claim the same free cell, yielding cars go first, then the car with the higher
   smith priority (shorter remaining distance, then random rank); the others stay. So the shield never bumps.
5. A car that backed up as part of a rule yield does not drive forward on the next step (the rule's cool-down); a car
   that backed up on the network's own decision is not restricted.
With --shield off, step 1 alone is played through the same loop (it reproduces evaluate.py's greedy numbers exactly).

Dynamics, horizon T = 16 N, cost and lower bound are those of evaluate.py. Noise keys PRNGKey(123 + pass) per chunk of
--chunk boards (64 in the paper), and the Smith rule's random rank uses the same seeds as run_baseline.py, pass r.

Usage: JAX_PLATFORMS=cpu python shield.py CHECKPOINT OUT.json --split test3 --sizes 6,8,10,12,16,20,24,32 --eps 0.05 --passes 3
(the original file's sha256 begins e6c999c0; this copy differs only in comments, imports and argument names)
"""
import argparse
import json
import random
import time

import numpy as np
import jax
import jax.numpy as jnp

from gridlock import checkpoints, sim, smith_rule
from gridlock.evaluation import TMUL
from gridlock.jax_env import Env, load_bank
from gridlock.networks import make_net

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("checkpoint")
ap.add_argument("out")
ap.add_argument("--split", default="test3")
ap.add_argument("--sizes", default="6,8,10,12,16,20,24,32")
ap.add_argument("--shield", default="on", choices=("on", "off"))
ap.add_argument("--eps", type=float, default=0.0)
ap.add_argument("--passes", type=int, default=1)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--chunk", type=int, default=64)
A = ap.parse_args()
params, arch = checkpoints.load(A.checkpoint)
net = make_net(arch)
STAY, FWD, BACK = sim.STAY, sim.FWD, sim.BACK


def shield_actions(b, pos, want, rank, cooldown, mem, tabu):
    rule_acts = smith_rule.rule_actions(b, pos, rank, "smith", cooldown, mem, tabu)
    occ = sim.occupancy(b, pos)
    K = len(pos)
    key = [(b.dist(i, pos[i]), rank[i]) for i in range(K)]
    acts = [STAY] * K
    claims = {}
    for i in range(K):
        if pos[i] < 0:
            continue
        a = rule_acts[i] if i in mem else want[i]
        if a == STAY:
            continue
        along = b.fwd_along(i, pos[i]) if a == FWD else b.back_along(i, pos[i])
        c = b.cell(i, along)
        if c is None:
            if a == FWD:
                acts[i] = FWD          # exit, claims nothing
            continue                   # backing off the board: stay
        if c in occ:
            continue                   # blocked: stay
        acts[i] = a
        claims.setdefault(c, []).append(((0,) if i in mem else (1,) + key[i]) + (i,))
    for c, who in claims.items():
        if len(who) > 1:
            win = min(who)[-1]
            for w in who:
                if w[-1] != win:
                    acts[w[-1]] = STAY
    return acts


res = {}
for n in [int(x) for x in A.sizes.split(",")]:
    path = f"banks/{A.split}_n{n}.npz"
    z = np.load(path)
    bank, N = load_bank(path)
    B = len(z["n_cars"]) if not A.limit else min(A.limit, len(z["n_cars"]))
    Kmax = bank["start"].shape[1]
    env = Env(N, Kmax)
    T, T_feat = 16 * N, TMUL * N
    v_inputs = jax.vmap(lambda st: env.inputs(st, T_feat))

    @jax.jit
    def logits(params, st):
        X, rot, cell = v_inputs(st)
        lg, _ = net.apply(params, X, rot, cell)
        return lg

    t0 = time.time()
    costs, succs, nplan = np.zeros((A.passes, B)), np.zeros((A.passes, B)), np.zeros((A.passes, B))
    for r in range(A.passes):
        key = jax.random.PRNGKey(123 + r)
        for s0 in range(0, B, A.chunk):
            ids = list(range(s0, min(B, s0 + A.chunk)))
            st = jax.vmap(lambda bb: env.state_of(bank, bb))(jnp.array(ids))
            boards = [sim.BankBoard(z, i) for i in ids]
            rngs = [random.Random(1_000_003 * r + i) for i in ids]      # same rank draws as the rule's pass r
            ranks = []
            for bd, rg in zip(boards, rngs):
                rk = list(range(bd.K))
                rg.shuffle(rk)
                ranks.append(rk)
            P = np.array(st["pos"])                                       # [chunk, Kmax], -1 = gone
            cost = np.zeros(len(ids))
            cools = [[False] * bd.K for bd in boards]
            mems = [{} for _ in boards]
            tabus = [{} for _ in boards]
            for t in range(T):
                on = P >= 0
                if not on.any():
                    break
                cost += on.sum(1)
                lg = logits(params, dict(st, pos=jnp.asarray(P, jnp.int32), t=jnp.full(len(ids), t, jnp.int32)))
                key, k1, k2 = jax.random.split(key, 3)
                a_net = np.asarray(jnp.where(jax.random.uniform(k2, P.shape) < A.eps,
                                             jax.random.categorical(k1, lg), jnp.argmax(lg, -1)))
                for j, bd in enumerate(boards):
                    pos = [int(x) for x in P[j, :bd.K]]
                    if all(p < 0 for p in pos):
                        continue
                    want = [int(x) for x in a_net[j, :bd.K]]
                    if A.shield == "on":
                        acts = shield_actions(bd, pos, want, ranks[j], cools[j], mems[j], tabus[j])
                        nplan[r, ids[j]] += len(mems[j])
                    else:
                        acts = want
                    new, moved_back = sim.step(bd, pos, acts)
                    cools[j] = [mb and (i in mems[j]) for i, mb in enumerate(moved_back)]
                    P[j, :bd.K] = new
            costs[r, ids] = cost
            succs[r, ids] = (P < 0).all(1)
    lb = np.asarray(z["lb"][:B], float)
    ratio = costs / lb
    res[n] = dict(passes=A.passes, shield=A.shield, eps=A.eps, boards=B, success=float(succs.mean()),
                  failed_runs=int((succs < 1).sum()), ratio_lb=float(ratio.mean()),
                  ratio_lb_board_se=float(ratio.mean(0).std(ddof=1) / np.sqrt(B)),
                  plan_car_steps_per_board=float(nplan.mean()), seconds=round(time.time() - t0, 1),
                  per_board_cost=costs.tolist(), per_board_success=succs.tolist())
    print(f"{A.split}_n{n} shield={A.shield} eps={A.eps}: success {succs.mean():.4f} failed_runs {(succs < 1).sum()} "
          f"ratio {ratio.mean():.4f} plan car-steps/board {nplan.mean():.1f} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(dict(checkpoint=A.checkpoint, split=A.split, res=res), open(A.out, "w"))
