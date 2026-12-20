"""PIBT (Okumura et al. 2019, Priority Inheritance with Backtracking) adapted to Gridlock's lane-bound cars.
Development on training banks only; frozen before any validation or test board was read.

Literature baseline, not tuned: the adaptation follows PIBT's Algorithm 1 as closely as the game allows.

PIBT per step (one-shot MAPF form, as in Okumura's reference implementation pypibt):
- Priorities: p_i = initial remaining distance / N^2 + a fixed random rank / (K N^2) (tie-break), plus 1 per step
  the car is still on the board. Since every car on the board gains 1 per step, the order is fixed: farther cars first.
- Cars are planned in descending priority; each unplanned car calls PIBT(i).
- PIBT(i): candidate actions ordered by remaining distance after the move: forward, stay, back (in one dimension
  there are no ties). For each candidate:
    stay      -> plan stay, success.
    forward off the board (exit) -> plan it, success.
    move into a cell reserved this step by a planned car -> skip.
    move into a cell occupied at the start of the step by car j -> Gridlock forbids entering a cell that is occupied
        at the start of the step (no "following"), so i cannot take it this step. Priority inheritance: if j is not
        yet planned, j is called with the request to vacate that cell (PIBT(j, c)); then i tries its next candidate.
    move into a free cell -> reserve it, plan the move, success.
- PIBT(j, c) (inherited request): only moves that move j's footprint away from c are candidates (forward if c lies
  behind j's centre along its heading, back if in front; both, forward first, for the middle cell of a truck); stay
  is not a candidate. If none succeeds, the call fails and j is left unplanned, free to plan its own move later.
  Development change (training boards only): the first version decided j as "stay" on failure, as
  grid PIBT does. On a grid that is forced (all of j's moves are blocked); here it is not, because i cannot enter the
  cell this step anyway, so j's own forward move conflicts with nothing. With "stay", 46 of 100 train_n16 boards froze
  with a car whose forward cell was free, held back every step by a higher-priority car's request.
Differences from grid PIBT, forced by the game: no following (so inheritance only clears the cell for the next
step), each car has at most three actions, and a car cannot step aside out of its lane. No deadlock-cycle breaking is
added: that is what the Smith-rule baseline adds, and the comparison shows what it buys.

eps > 0: each step, each car independently replaces its action, with probability eps, by one of stay/forward/back
drawn uniformly (same noise as the Smith rule with eps > 0).

Dynamics, cost, horizon (T = 16 N) and lower bound come from gridlock/sim.py, which replicates the JAX environment.
"""
import random

import numpy as np

from gridlock.sim import BACK, FWD, STAY, BankBoard, occupancy, step


def pibt_actions(b, pos, prio, rng):
    K = len(pos)
    occ = occupancy(b, pos)
    plan = [None] * K
    reserved = {}
    for i in range(K):
        if pos[i] < 0:
            plan[i] = STAY

    def entered(i, a):
        """Cell entered by car i under action a; 'exit' if it leaves; None if illegal (backing off the board)."""
        along = b.fwd_along(i, pos[i]) if a == FWD else b.back_along(i, pos[i])
        c = b.cell(i, along)
        if c is None:
            return "exit" if a == FWD else None
        return c

    def away_moves(j, c):
        cells = b.cells(j, pos[j])
        k = cells.index(c)                     # index along the lane, low end first
        L = b.length[j]
        # lane positions increase with k; forward is +1 along the lane if d == 1
        mid = (L - 1) / 2
        if k == mid:
            return [FWD, BACK]
        low_side = k < mid                     # c is at the low end of j
        # moving toward the high end moves j away from a low-end cell
        toward_high = FWD if b.d[j] == 1 else BACK
        toward_low = BACK if b.d[j] == 1 else FWD
        return [toward_high] if low_side else [toward_low]

    def pibt(i, req=None):
        cands = [FWD, STAY, BACK] if req is None else away_moves(i, req)
        for a in cands:
            if a == STAY:
                plan[i] = STAY
                return True
            c = entered(i, a)
            if c is None:
                continue
            if c == "exit":
                plan[i] = a
                return True
            if c in reserved:
                continue
            if c in occ:
                j = occ[c]
                if j != i and plan[j] is None:
                    plan[j] = "busy"            # in the inheritance chain; not callable again this step
                    ok = pibt(j, c)
                    if not ok:
                        plan[j] = None          # dev change 1 (see docstring): j stays free to plan its own move
                continue
            reserved[c] = i
            plan[i] = a
            return True
        plan[i] = STAY
        return False

    order = sorted((i for i in range(K) if pos[i] >= 0), key=lambda i: -prio[i])
    for i in order:
        if plan[i] is None:
            plan[i] = "busy"
            pibt(i)
    return [STAY if a in (None, "busy") else a for a in plan]


def play(b, eps, seed):
    rng = random.Random(seed)
    K = b.K
    rank = list(range(K))
    rng.shuffle(rank)
    nn = b.N * b.N
    prio = [b.dist(i, b.start[i]) / nn + rank[i] / (K * nn) for i in range(K)]
    pos = list(b.start)
    T = 16 * b.N
    cost = 0
    backups = 0
    for t in range(T):
        on = sum(1 for p in pos if p >= 0)
        if on == 0:
            break
        cost += on
        acts = pibt_actions(b, pos, prio, rng)
        if eps > 0:
            acts = [rng.choice((STAY, FWD, BACK)) if (pos[i] >= 0 and rng.random() < eps) else a
                    for i, a in enumerate(acts)]
        new, moved_back = step(b, pos, acts)
        backups += sum(moved_back)
        pos = new
        for i in range(K):
            if pos[i] >= 0:
                prio[i] += 1
    left = sum(1 for p in pos if p >= 0)
    return dict(cost=float(cost), success=left == 0, left=left, backups=backups)


def work(job):
    path, bidx, eps, seed = job
    z = np.load(path)
    b = BankBoard(z, bidx)
    r = play(b, eps, seed)
    r["ratio"] = r["cost"] / b.lb
    return r
