"""Pure-Python Gridlock simulator on bank boards, used by every non-network method (Smith rule, PIBT- and
LaCAM-style planners, the shield).

`step` reproduces the JAX environment (gridlock/jax_env.py, Env.move) exactly: all cars move at once, a move is legal
only into a cell that is on the board and empty at the start of the step, a car whose front is at its exit edge and
moves forward leaves, and if two or more cars claim the same empty cell none of them moves (a bump).
Positions: pos[i] is the lane index of car i's low end, or -1 once the car has left.
"""
STAY, FWD, BACK = 0, 1, 2


class BankBoard:
    """Board `b` of a bank file `z` (an opened .npz), in plain Python lists."""

    def __init__(self, z, b):
        self.N = int(z["n"])
        k = int(z["n_cars"][b])
        self.K = k
        self.horiz = [int(x) for x in z["horiz"][b][:k]]
        self.line = [int(x) for x in z["line"][b][:k]]
        self.length = [int(x) for x in z["length"][b][:k]]
        self.d = [int(x) for x in z["d"][b][:k]]
        self.start = [int(x) for x in z["start"][b][:k]]
        self.lb = float(z["lb"][b])
        assert all(p >= 0 for p in self.start)

    def cell(self, i, along):
        """Cell index of lane position `along` of car i, or None if off the board."""
        if along < 0 or along >= self.N:
            return None
        return self.line[i] * self.N + along if self.horiz[i] else along * self.N + self.line[i]

    def cells(self, i, p):
        return [self.cell(i, p + k) for k in range(self.length[i])]

    def fwd_along(self, i, p):
        return p + self.length[i] if self.d[i] == 1 else p - 1

    def back_along(self, i, p):
        return p - 1 if self.d[i] == 1 else p + self.length[i]

    def front_cell(self, i, p):
        return self.cell(i, p + self.length[i] - 1 if self.d[i] == 1 else p)

    def rear_cell(self, i, p):
        return self.cell(i, p if self.d[i] == 1 else p + self.length[i] - 1)

    def dist(self, i, p):
        if p < 0:
            return 0
        return (self.N - (p + self.length[i])) + 1 if self.d[i] == 1 else p + 1


def occupancy(b, pos):
    occ = {}
    for i, p in enumerate(pos):
        if p >= 0:
            for c in b.cells(i, p):
                occ[c] = i
    return occ


def step(b, pos, acts):
    """Exactly jax_env.Env.move: legality from the start-of-step board, bump = nobody enters a doubly claimed cell."""
    occ = occupancy(b, pos)
    claims, prop = {}, {}
    for i, a in enumerate(acts):
        if pos[i] < 0 or a == STAY:
            continue
        along = b.fwd_along(i, pos[i]) if a == FWD else b.back_along(i, pos[i])
        c = b.cell(i, along)
        if c is None:
            if a == FWD:
                prop[i] = -1           # exits; claims no cell
            continue                   # backing off the board is illegal
        if c in occ:
            continue
        prop[i] = pos[i] + (b.d[i] if a == FWD else -b.d[i])
        claims.setdefault(c, []).append(i)
    new = list(pos)
    for i, np_ in prop.items():
        if np_ == -1:
            new[i] = -1
    for c, who in claims.items():
        if len(who) == 1:
            new[who[0]] = prop[who[0]]
    moved_back = [acts[i] == BACK and new[i] != pos[i] for i in range(len(pos))]
    return new, moved_back

