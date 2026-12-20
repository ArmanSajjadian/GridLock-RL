"""Hand-coded decentralized priority rule ("Smith rule"): the paper's main non-learned baseline.

No learning. Every car runs the same rule from the state at the start of the step:

1. Wish: drive forward. A car whose forward cell is empty (or which can exit) asks for it.
2. Contests: when several cars ask for the same empty cell, only the highest-priority one moves; the rest stay. So the
   rule never bumps.
3. Blocking chains: a car whose forward cell is held by another car waits. Following "who blocks whom" from any car
   ends either at a car that can move (the chain will flow) or in a cycle (a deadlock: no car in it can ever drive
   forward). For each cycle, one member is chosen to back off the cell its predecessor in the cycle waits for, as
   far as needed. If a car stands in its way, that car is asked (recursively, at most 3 cars deep, never a member of
   the cycle) to clear the one cell needed, by moving forward or back. Among the possible plans the one involving the
   fewest cars is chosen, then the one whose backing member has the lowest priority.
4. Yields persist: a car in a plan keeps moving in its direction until it no longer covers its cell, then holds until
   the car it made room for has moved (or a timeout of 4 x length + 8 steps). A plan whose next cell is blocked by a car
   that nobody asked to move is dropped and the cycle is planned again.
5. Tabu: a car that was just given a cell is not chosen to give that same cell back for 20 steps.
6. A car that backed up does not drive forward on the next step (cool-down). Plan moves take precedence over forward
   wishes when they claim the same cell.

Priorities (smaller key = goes first):
  smith : (remaining free-road distance, fixed random rank). Shortest remaining distance first, the unit-weight case
          of Smith's rule; ties broken by a random rank drawn once per board.
  fixed : (fixed random rank) only, as in prioritized planning with a fixed order.

eps > 0: each step, each car on the board independently replaces its action, with probability eps, by one of
stay / forward / back drawn uniformly.

The rule was developed on training boards and on unregistered development boards from the same generator, and frozen
before it saw any validation board (the original file's sha256 begins cd6a66c3; this copy differs from it only in
comments, imports and the BankBoard name, and reproduces its per-board results, see README).
Horizon T = 16 N; each car pays 1 per step on the board; unfinished cars are charged T.
"""
import random

import numpy as np

from gridlock.sim import BACK, FWD, STAY, BankBoard, occupancy, step

TABU = 20      # steps a car that was given a cell is not asked to give it back


def lane_along(b, i, c):
    """Lane position of cell c in car i's lane."""
    return c % b.N if b.horiz[i] else c // b.N


def rule_actions(b, pos, rank, prio, cooldown, mem, tabu):
    """mem: persistent yields, car -> dict(cell, dir, ben, ben_pos, left). tabu: (car, cell) -> steps left during which
    that car, having just been given that cell, is not asked to give it back. Both updated in place."""
    occ = occupancy(b, pos)
    K = len(pos)
    key = [((b.dist(i, pos[i]), rank[i]) if prio == "smith" else (rank[i],)) for i in range(K)]
    on = [i for i in range(K) if pos[i] >= 0]
    fcell, nxt, can_fwd = {}, {}, {}
    for i in on:
        c = b.cell(i, b.fwd_along(i, pos[i]))
        fcell[i] = c
        if c is None:                  # at the edge: exits
            can_fwd[i] = True
        elif c in occ:
            nxt[i] = occ[c]
            can_fwd[i] = False
        else:
            can_fwd[i] = True

    def back_free(j):
        c = b.cell(j, b.back_along(j, pos[j]))
        return c is not None and c not in occ

    def free_behind(j):
        n, p = 0, pos[j]
        while True:
            c = b.cell(j, b.back_along(j, p))
            if c is None or c in occ:
                return n
            n += 1
            p -= b.d[j]

    def backs_needed(j, c):
        a = lane_along(b, j, c)
        return pos[j] + b.length[j] - a if b.d[j] == 1 else a - pos[j] + 1

    def covers(k, c):
        return occ.get(c) == k

    def plan_vacate(k, c, depth, banned):
        """Moves that get car k off cell c: list of (car, dir, cell, beneficiary). k moves in one direction; the first
        car in its way (if any) is asked, recursively, to clear the one cell k needs. None if impossible."""
        best = None
        for dr in (BACK, FWD):
            step_d = b.d[k] if dr == FWD else -b.d[k]
            a = lane_along(b, k, c)
            # moves until k no longer covers lane position a
            need = (a - pos[k] + 1) if step_d == 1 else (pos[k] + b.length[k] - a)
            p, plan, ok = pos[k], [(k, dr, c)], True
            for _ in range(need):
                ent = p + b.length[k] if step_d == 1 else p - 1
                cc = b.cell(k, ent)
                if cc is None:
                    ok = dr == FWD       # driving off the board forward is exiting: covers nothing any more
                    break
                if cc in occ and occ[cc] != k:
                    q = occ[cc]
                    if depth == 0 or q in banned or q in mem:
                        ok = False
                        break
                    sub = plan_vacate(q, cc, depth - 1, banned | {k})
                    if sub is None:
                        ok = False
                        break
                    plan += sub
                    break               # one obstruction per car; it moves on once that cell is clear
                p += step_d
            if ok and (best is None or len(plan) < len(best)):
                best = plan
        return best

    for kc in list(tabu):
        tabu[kc] -= 1
        if tabu[kc] <= 0:
            del tabu[kc]

    # 1. update persistent yields: release once the cell is clear and the beneficiary has moved, or on timeout
    for j in list(mem):
        m = mem[j]
        m["left"] -= 1
        ben_moved = m["ben"] is None or pos[m["ben"]] != m["ben_pos"]
        if pos[j] < 0 or m["left"] <= 0 or (not covers(j, m["cell"]) and ben_moved):
            del mem[j]
    for j in list(mem):                                   # stale: its way is blocked by a car nobody asked to move
        m = mem[j]
        if covers(j, m["cell"]):
            along = b.fwd_along(j, pos[j]) if m["dir"] == FWD else b.back_along(j, pos[j])
            c = b.cell(j, along)
            if c is not None and c in occ and occ[c] not in mem:
                del mem[j]

    # 2. cycles in the functional graph i -> nxt[i]
    state = {}
    cycles = []
    for s in on:
        if s in state:
            continue
        path, i = [], s
        while i is not None and i not in state:
            state[i] = s
            path.append(i)
            i = nxt.get(i)
        if i is not None and state.get(i) == s:          # closed a new cycle
            cycles.append(path[path.index(i):])

    for cyc in cycles:
        if any(j in mem for j in cyc):
            continue                                      # a yield for this cycle is under way
        pred = {nxt[i]: i for i in cyc}
        opts = []
        for j in cyc:
            # j backs off the cell its predecessor waits for; other cycle members may not be pushed
            if (j, fcell[pred[j]]) in tabu:
                continue
            pl = plan_vacate(j, fcell[pred[j]], 3, frozenset(cyc) - {j})
            if pl is not None and pl[0][1] == BACK:
                opts.append((len(pl), tuple(-x for x in key[j]), j, pl))
        if not opts:
            continue
        _, _, j, pl = min(opts)
        prev = pred[j]
        tabu[(prev, fcell[prev])] = TABU
        for (car, dr, c) in pl:
            if car in mem:
                continue
            mem[car] = dict(cell=c, dir=dr, ben=prev, ben_pos=pos[prev], left=4 * b.length[car] + 8)
            prev = car

    # 3. yielding cars move off their cell (in their chosen direction) when the next cell is free, then hold
    special = {}
    for j, m in mem.items():
        if covers(j, m["cell"]):
            along = b.fwd_along(j, pos[j]) if m["dir"] == FWD else b.back_along(j, pos[j])
            c = b.cell(j, along)
            free = (c is None and m["dir"] == FWD) or (c is not None and c not in occ)
            special[j] = m["dir"] if free else STAY
        else:
            special[j] = STAY

    acts = [STAY] * K
    claims = {}
    for i, a in special.items():
        acts[i] = a
        if a == STAY:
            continue
        along = b.fwd_along(i, pos[i]) if a == FWD else b.back_along(i, pos[i])
        c = b.cell(i, along)
        if c is not None:
            claims.setdefault(c, []).append((0, i))
    for i in on:
        if i in special or not can_fwd[i] or cooldown[i]:
            continue
        acts[i] = FWD
        if fcell[i] is not None:
            claims.setdefault(fcell[i], []).append((1,) + key[i] + (i,))
    for c, who in claims.items():
        if len(who) > 1:
            win = min(who)[-1]
            for w in who:
                if w[-1] != win:
                    acts[w[-1]] = STAY
    return acts


def play(b, prio, eps, seed):
    rng = random.Random(seed)
    K = b.K
    rank = list(range(K))
    rng.shuffle(rank)
    pos = list(b.start)
    T = 16 * b.N
    cost = 0
    cooldown = [False] * K
    mem, tabu = {}, {}
    bumps = backups = 0
    for t in range(T):
        on = sum(1 for p in pos if p >= 0)
        if on == 0:
            break
        cost += on
        if prio == "greedy":
            acts = [FWD] * K
        else:
            acts = rule_actions(b, pos, rank, prio, cooldown, mem, tabu)
        if eps > 0:
            acts = [rng.choice((STAY, FWD, BACK)) if (pos[i] >= 0 and rng.random() < eps) else a
                    for i, a in enumerate(acts)]
        new, moved_back = step(b, pos, acts)
        cooldown = moved_back
        backups += sum(moved_back)
        pos = new
    left = sum(1 for p in pos if p >= 0)
    return dict(cost=float(cost), success=left == 0, left=left, backups=backups)


def work(job):
    path, bidx, prio, eps, seed = job
    z = np.load(path)
    b = BankBoard(z, bidx)
    r = play(b, prio, eps, seed)
    r["ratio"] = r["cost"] / b.lb
    return r

