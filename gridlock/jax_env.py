"""Batched Gridlock dynamics and network inputs in JAX, for one board width N with K car slots.

Same rules as gridlock/game.py (checked step by step by selftest.py). A car's state is (horiz, line, length, d, pos):
it lives in row `line` if horiz == 1 else column `line`, has `length` cells, exits toward the high index if d == +1
or the low index if d == -1, and pos is the lane index of its low end (-1 once it has left).

The network sees the whole board from each car's point of view, rotated so that the car's exit points east. Because
cars head in only four directions, the four rotated boards are computed once per board and each car reads the
network's output at its own front cell in its own rotation (equivalent to every car running the network itself).
Input channels per rotated board (7): cells holding cars heading E, W, S, N in that frame; car front cells; an
inside-the-board channel (zero padding marks the edges, which are the exits); and t / T_feat, the elapsed fraction of
the training horizon.
"""
import numpy as np
import jax.numpy as jnp

VEC = {0: (0, 1), 1: (0, -1), 2: (1, 0), 3: (-1, 0)}     # E, W, S, N
INV_VEC = {v: k for k, v in VEC.items()}


def _T(h, r, c, N):
    return [(r, c), (r, N - 1 - c), (c, r), (c, N - 1 - r)][h]


def _TV(h, dr, dc):
    return [(dr, dc), (dr, -dc), (dc, dr), (dc, -dr)][h]


RELH = np.array([[INV_VEC[_TV(h, *VEC[g])] for g in range(4)] for h in range(4)], np.int32)
RELH_INV = np.argsort(RELH, axis=1).astype(np.int32)     # RELH_INV[r][c'] = g with RELH[r][g] = c'


def load_bank(path):
    z = np.load(path)
    return {k: jnp.asarray(z[k]) for k in ("horiz", "line", "length", "d", "start", "n_cars", "lb")}, int(z["n"])


class Env:
    """Gridlock dynamics for one board size N with K car slots."""

    def __init__(self, N, K):
        self.N, self.K, self.NC = N, K, N * N
        fwd = np.zeros((4, self.NC), np.int32)
        for h in range(4):
            for r in range(N):
                for c in range(N):
                    rr, cc = _T(h, r, c, N)
                    fwd[h, r * N + c] = rr * N + cc
        self.FWD = jnp.asarray(fwd)
        self.INV = jnp.asarray(np.argsort(fwd, axis=1).astype(np.int32))

    def lane_idx(self, horiz, line, along):
        N = self.N
        r = jnp.where(horiz == 1, line, along)
        c = jnp.where(horiz == 1, along, line)
        return jnp.clip(r, 0, N - 1) * N + jnp.clip(c, 0, N - 1)

    def cells(self, st):
        k = jnp.arange(3)
        along = st["pos"][:, None] + k[None, :]
        idx = self.lane_idx(st["horiz"][:, None], st["line"][:, None], along)
        valid = (st["pos"][:, None] >= 0) & (k[None, :] < st["length"][:, None])
        return idx, valid

    def move(self, st, a):
        """One simultaneous step under actions a (0 stay, 1 forward, 2 back). Returns new positions and event flags."""
        N, NC = self.N, self.NC
        pos, horiz, line, length, d = st["pos"], st["horiz"], st["line"], st["length"], st["d"]
        onboard = pos >= 0
        idx, valid = self.cells(st)
        occ = jnp.zeros(NC).at[idx.reshape(-1)].add(valid.reshape(-1).astype(jnp.float32))

        def legal_of(act):
            delta = jnp.where(act == 1, d, jnp.where(act == 2, -d, 0))
            entered = jnp.where(delta == 1, pos + length, pos - 1)
            inb = (entered >= 0) & (entered < N)
            eidx = self.lane_idx(horiz, line, entered)
            is_exit = (act == 1) & ~inb
            legal = onboard & (act != 0) & (is_exit | (inb & (occ[eidx] == 0)))
            return delta, eidx, is_exit, legal

        delta, eidx, is_exit, legal = legal_of(a)
        claimer = legal & ~is_exit
        claims = jnp.zeros(NC).at[eidx].add(claimer.astype(jnp.float32))
        bumped = claimer & (claims[eidx] > 1)
        mv = legal & ~bumped
        newpos = jnp.where(mv & is_exit, -1, jnp.where(mv, pos + delta, pos))
        fwd_ok = legal_of(jnp.ones_like(a))[3]
        ev = dict(backup=mv & (a == 2), wait=onboard & (a == 0) & fwd_ok, bump=bumped)
        return newpos, ev

    def inputs(self, st, T):
        """Rotated board tensors [4, N, N, 7] and each car's (rotation, cell) readout index."""
        N, NC = self.N, self.NC
        idx, valid = self.cells(st)
        onboard = st["pos"] >= 0
        h = jnp.where(st["horiz"] == 1, jnp.where(st["d"] > 0, 0, 1), jnp.where(st["d"] > 0, 2, 3))
        heads = jnp.zeros((NC, 4)).at[idx.reshape(-1), jnp.repeat(h, 3)].add(valid.reshape(-1).astype(jnp.float32))
        fr_along = jnp.where(st["d"] > 0, st["pos"] + st["length"] - 1, st["pos"])
        fr = self.lane_idx(st["horiz"], st["line"], fr_along)
        front = jnp.zeros(NC).at[fr].add(onboard.astype(jnp.float32))
        H = heads[self.INV]                                            # [4, NC, 4] absolute headings
        H = jnp.take_along_axis(H, jnp.asarray(RELH_INV)[:, None, :], axis=2)   # headings in each frame
        F = front[self.INV][..., None]
        chans = [H, F, jnp.ones_like(F), jnp.full_like(F, st["t"] / T)]
        X = jnp.concatenate(chans, -1)
        cell = self.FWD[h, fr]
        return X.reshape(4, N, N, X.shape[-1]), h, cell

    def state_of(self, bank, b):
        st = {k: bank[k][b].astype(jnp.int32) for k in ("horiz", "line", "length", "d")}
        st.update(pos=bank["start"][b].astype(jnp.int32), n=bank["n_cars"][b], board=b, t=jnp.int32(0),
                  cost=jnp.float32(0.0))
        return st
