"""LaCAM (Okumura 2022, arXiv:2211.13432, Algorithm 1) adapted to Gridlock's lane-bound cars, with PIBT-lanes
(gridlock/pibt_lanes.py) as the configuration generator. Developed on training banks and unregistered development
boards only; frozen before any validation read. Reports LaCAM's first solution (no anytime refinement as in LaCAM*).

High level (Algorithm 1, DFS with a stack Open and an Explored table keyed by configuration):
  node N = (config, constraint queue (FIFO), order, parent). Loop: N = Open.top(); goal (all cars out) -> backtrack;
  empty queue -> pop; else pop constraint C; if depth(C) < number of cars on the board, the next car in N.order is
  branched on every legal action (stay, forward, back; order randomised per node as in LaCAM's implementation note);
  the generator is called with C's constraints; an unseen successor is pushed with a fresh queue.
  Reinsert variant (LaCAM section 3.3): a known successor is pushed back on Open.
Generator: the constrained cars' actions are pinned (their entered cells reserved first); PIBT-lanes plans the
  rest; the successor is step() of the joint action (the game's own dynamics). It returns None if a pinned action
  does not happen (illegal into an occupied cell, or bumped).
Order: cars on the board, PIBT priority (farther-from-exit first at the start, then by time on the board, both equal
  for every car here, so the order is fixed per board; a fixed random rank breaks ties).
Completeness (Thm 1) carries over on a finite board: the low level enumerates every joint action reachable from a
  configuration. A per-board node/time budget makes it incomplete in practice; a board not solved within budget, or
  solved with a plan longer than T = 16 N, counts as failed (charged like the other methods: unfinished cars cost T).
"""
import random
import time
from collections import deque

import numpy as np

from gridlock.pibt_lanes import pibt_actions
from gridlock.sim import BACK, FWD, STAY, BankBoard, occupancy, step



def generator(b, pos, prio, pins, rng):
    """pins: dict car -> action. Returns the successor configuration or None."""
    acts = pibt_actions_pinned(b, pos, prio, pins)
    new, _ = step(b, pos, acts)
    for i, a in pins.items():
        want = pos[i] if a == STAY else (-1 if moved_off(b, i, pos[i], a) else pos[i] + (b.d[i] if a == FWD else -b.d[i]))
        if new[i] != want:
            return None
    return tuple(new)


def moved_off(b, i, p, a):
    return a == FWD and b.cell(i, b.fwd_along(i, p)) is None


def pibt_actions_pinned(b, pos, prio, pins):
    """PIBT-lanes with some cars' actions fixed: pinned cars are planned first with their pinned action (their entered
    cell reserved), then PIBT plans the rest exactly as pibt_lanes.pibt_actions, treating pinned cars as planned."""
    if not pins:
        return pibt_actions(b, pos, prio, None)
    # Re-implementation with pins (kept identical to pibt_lanes.pibt_actions otherwise).
    K = len(pos)
    occ = occupancy(b, pos)
    plan = [None] * K
    reserved = {}
    for i in range(K):
        if pos[i] < 0:
            plan[i] = STAY
    for i, a in pins.items():
        plan[i] = a
        if a != STAY:
            along = b.fwd_along(i, pos[i]) if a == FWD else b.back_along(i, pos[i])
            c = b.cell(i, along)
            if c is not None:
                if c in reserved:
                    return [STAY if x in (None, "busy") else x for x in plan]  # conflicting pins: generator fails
                reserved[c] = i

    def entered(i, a):
        along = b.fwd_along(i, pos[i]) if a == FWD else b.back_along(i, pos[i])
        c = b.cell(i, along)
        if c is None:
            return "exit" if a == FWD else None
        return c

    def away_moves(j, c):
        cells = b.cells(j, pos[j])
        k = cells.index(c)
        L = b.length[j]
        mid = (L - 1) / 2
        if k == mid:
            return [FWD, BACK]
        toward_high = FWD if b.d[j] == 1 else BACK
        toward_low = BACK if b.d[j] == 1 else FWD
        return [toward_high] if k < mid else [toward_low]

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
                    plan[j] = "busy"
                    if not pibt(j, c):
                        plan[j] = None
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


def lacam(b, seed, budget_s):
    rng = random.Random(seed)
    K = b.K
    rank = list(range(K))
    rng.shuffle(rank)
    nn = b.N * b.N
    prio = [b.dist(i, b.start[i]) / nn + rank[i] / (K * nn) for i in range(K)]
    order_all = sorted(range(K), key=lambda i: -prio[i])
    start = tuple(b.start)
    # node: [config, queue of constraints (tuple of (car, action)), order, parent]
    root = [start, deque([()]), [i for i in order_all if start[i] >= 0], None]
    explored = {start: root}
    open_ = [root]
    t0 = time.time()
    nodes = 1
    while open_:
        if time.time() - t0 > budget_s:
            return None, nodes, time.time() - t0
        N = open_[-1]
        cfg = N[0]
        if all(p < 0 for p in cfg):
            path = []
            while N is not None:
                path.append(N[0])
                N = N[3]
            return path[::-1], nodes, time.time() - t0
        if not N[1]:
            open_.pop()
            continue
        C = N[1].popleft()
        d = len(C)
        if d < len(N[2]):
            i = N[2][d]
            acts = [STAY, FWD, BACK]
            rng.shuffle(acts)
            for a in acts:
                N[1].append(C + ((i, a),))
        q = generator(b, list(cfg), prio, dict(C), rng)
        if q is None:
            continue
        if q in explored:
            open_.append(explored[q])      # reinsert variant
            continue
        Nn = [q, deque([()]), [i for i in order_all if q[i] >= 0], N]
        explored[q] = Nn
        open_.append(Nn)
        nodes += 1
    return None, nodes, time.time() - t0


def work(job):
    path, bidx, seed, budget_s = job
    z = np.load(path)
    b = BankBoard(z, bidx)
    sol, nodes, secs = lacam(b, seed, budget_s)
    T = 16 * b.N
    if sol is None:
        return dict(cost=float(T * b.K), success=False, steps=None, nodes=nodes, secs=secs, ratio=T * b.K / b.lb,
                    timeout=True)
    steps = len(sol) - 1
    # cost: each car pays 1 per step on the board (configs 0..steps-1 have it on the board if p >= 0)
    cost = sum(sum(1 for p in c if p >= 0) for c in sol[:-1])
    ok = steps <= T
    if not ok:  # plan longer than the horizon: cars still on the board at T are charged T
        cost = float(sum(min(next((t for t, c in enumerate(sol) if c[i] < 0), T), T) for i in range(b.K)))
    return dict(cost=float(cost), success=ok, steps=steps, nodes=nodes, secs=secs, ratio=cost / b.lb, timeout=False)
