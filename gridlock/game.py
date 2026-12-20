"""Gridlock rules: the reference (pure-Python) implementation used by the board generator.

- N x N board. Each car sits in one lane: a row if it is horizontal, a column if it is vertical. Its length is
  2 (car) or 3 (truck), and it has a fixed exit at one end of its lane.
- Every step, each car still on the board picks 0 = stay, 1 = forward (toward its exit), 2 = backward. All cars move
  at the same time.
- A move is legal if the single cell the car enters is on the board and empty at the start of the step. A car whose
  front is at the edge and moves forward leaves the board.
- If two cars try to enter the same cell in the same step, neither moves (a "bump").
- Cost: each car pays 1 for every step it is still on the board. Its exit time T_i is the step on which it leaves.
  The team's cost is sum_i T_i.

The batched JAX version used for training and evaluation is gridlock/jax_env.py; `selftest.py` checks that the two
agree step by step.
"""
from dataclasses import dataclass

STAY, FWD, BACK = 0, 1, 2
EXITED = -1


@dataclass(frozen=True)
class Car:
    horiz: bool   # True: lives in row `line`; False: lives in column `line`
    line: int
    length: int
    d: int        # +1 exits toward the high index (right/down), -1 toward the low index (left/up)


class Board:
    def __init__(self, cars, start, n=6):
        self.cars = tuple(cars)
        self.start = tuple(start)
        self.n = n
        # mask[i][p]: bitmask of the cells car i covers when its low end is at lane index p
        self.mask = [[self._cells_mask(c, p) for p in range(n - c.length + 1)] for c in self.cars]

    # ---- geometry -------------------------------------------------------------------------
    def _bit(self, c, idx):
        r, col = (c.line, idx) if c.horiz else (idx, c.line)
        return 1 << (r * self.n + col)

    def _cells_mask(self, c, p):
        m = 0
        for k in range(c.length):
            m |= self._bit(c, p + k)
        return m

    def occ(self, s):
        m = 0
        for i, p in enumerate(s):
            if p != EXITED:
                m |= self.mask[i][p]
        return m

    def dist(self, i, p):
        """Forward moves car i still needs to leave the board, ignoring every other car."""
        if p == EXITED:
            return 0
        c = self.cars[i]
        return (self.n - (p + c.length)) + 1 if c.d == 1 else p + 1

    def target(self, i, p, a):
        """(new_p, entered_bit) for a FWD/BACK move, ignoring other cars; None if off the board backward.
        entered_bit is 0 when the move takes the car off the board."""
        c = self.cars[i]
        delta = c.d if a == FWD else -c.d
        entered = p + c.length if delta == 1 else p - 1
        if 0 <= entered < self.n:
            return p + delta, self._bit(c, entered)
        if a == FWD:
            return EXITED, 0
        return None

    def options(self, s, i, occ=None):
        """Legal (action, new_p, entered_bit) for car i on its own, given the board at the start of the step."""
        p = s[i]
        if p == EXITED:
            return [(STAY, EXITED, 0)]
        occ = self.occ(s) if occ is None else occ
        out = [(STAY, p, 0)]
        for a in (FWD, BACK):
            t = self.target(i, p, a)
            if t is not None and not (t[1] & occ):
                out.append((a, t[0], t[1]))
        return out

    # ---- dynamics -------------------------------------------------------------------------
    def step(self, s, actions):
        """Simultaneous step. Returns (new_state, info) with per-car flags."""
        occ = self.occ(s)
        k = len(s)
        claims = {}
        prop = list(s)
        moved = [False] * k
        blocked = [False] * k      # tried to move into an occupied cell, or off the board backward
        for i, a in enumerate(actions):
            if s[i] == EXITED or a == STAY:
                continue
            t = self.target(i, s[i], a)
            if t is None or (t[1] & occ):
                blocked[i] = True
                continue
            prop[i] = t[0]
            moved[i] = True
            if t[1]:
                claims.setdefault(t[1], []).append(i)
        bumped = [False] * k
        for bit, who in claims.items():
            if len(who) > 1:
                for i in who:
                    prop[i] = s[i]
                    moved[i] = False
                    bumped[i] = True
        return tuple(prop), dict(moved=moved, blocked=blocked, bumped=bumped)

    def done(self, s):
        return all(p == EXITED for p in s)




def _car_from_cells(cells, heading, n):
    rows = {r for r, _ in cells}
    horiz = len(rows) == 1
    if horiz:
        line, p = cells[0][0], min(c for _, c in cells)
        d = heading[1]
    else:
        line, p = cells[0][1], min(r for r, _ in cells)
        d = heading[0]
    return Car(horiz, line, len(cells), d), p



def make_noisy_greedy(eps):
    """Selfish, but with probability eps a car makes a random move (a crude way to break bumps)."""
    def pol(b, s, rng):
        return [(rng.choice((STAY, FWD, BACK)) if rng.random() < eps else FWD) if p != EXITED else STAY
                for p in s]
    return pol


def rollout(b, policy, rng, T=100):
    s = b.start
    states, acts = [s], []
    exit_t = [None] * len(s)
    stats = dict(backups=0, bumps=0, blocked=0)
    for t in range(1, T + 1):
        a = policy(b, s, rng)
        ns, info = b.step(s, a)
        stats["backups"] += sum(1 for i, m in enumerate(info["moved"]) if m and a[i] == BACK)
        stats["bumps"] += sum(info["bumped"])
        stats["blocked"] += sum(info["blocked"])
        for i, (p0, p1) in enumerate(zip(s, ns)):
            if p0 != EXITED and p1 == EXITED:
                exit_t[i] = t
        s = ns
        states.append(s)
        acts.append(tuple(a))
        if b.done(s):
            break
    cost = sum(e if e is not None else T for e in exit_t)
    left = sum(1 for e in exit_t if e is None)
    return dict(success=left == 0, cost=cost, cars_left=left, steps=len(acts),
                states=states, actions=acts, **stats)

