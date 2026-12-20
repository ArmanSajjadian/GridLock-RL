"""Random Gridlock boards and the bank files built from them.

Generator (scale-invariant knobs, the same at every width N):
- density: target share of cells covered by cars (0.35);
- rings: gridlock rings (four cars around a 2x2 square, each blocking the next) per 36 cells (1.0);
- trucks: 25% of random cars have length 3.
Exits are chosen so that no lane ever holds two cars that must drive through each other (along each lane: cars
exiting toward the low end, then cars exiting toward the high end). This removes the commonest unsolvable pattern by
construction. A board is kept only if a noisy-greedy rollout (each car drives forward, or with probability 0.3 takes
a uniformly random action) clears it within 16 N steps in one of 8 tries; so the very hardest boards are missing.

Bank file (.npz) arrays: horiz, line, length, d, start [B, K] (unused car slots: start = -1), n (board width), n_cars,
lb (free-road lower bound), seed (the board's random seed), noisy_cost (cost of the first noisy rollout that cleared
the board).
"""
import random

import numpy as np

from gridlock.game import Board, Car, _car_from_cells, make_noisy_greedy, rollout


def _lane_ok(cars, start, new_car, new_p):
    """No facing pair in the new car's lane after adding it."""
    lane = [(p, c.d) for c, p in zip(cars, start) if c.horiz == new_car.horiz and c.line == new_car.line]
    lane.append((new_p, new_car.d))
    lane.sort()
    seen_plus = False
    for _, d in lane:
        if d == 1:
            seen_plus = True
        elif seen_plus:
            return False
    return True


def _ring_cars(rng, n, r, c, k):
    ring = [
        ([(r + 1, c - 1), (r + 1, c)], (0, 1)),
        ([(r + 1, c + 1), (r + 2, c + 1)], (-1, 0)),
        ([(r, c + 1), (r, c + 2)], (0, -1)),
        ([(r - 1, c), (r, c)], (1, 0)),
    ]

    def tf(cell, h):
        (y, x), (dy, dx) = cell, h
        if k & 1:
            x, dx = n - 1 - x, -dx
        if k & 2:
            y, dy = n - 1 - y, -dy
        if k & 4:
            y, x, dy, dx = x, y, dx, dy
        return (y, x), (dy, dx)

    out = []
    for cells, h in ring:
        new = [tf(cl, h) for cl in cells]
        out.append(([cl for cl, _ in new], new[0][1]))
    return out


def scaled_board(rng, n, density=0.35, rings_per_36=1.0, p_truck=0.25):
    cars, start, taken = [], [], set()
    # rings: Poisson-ish count with the right mean (at least one)
    mean_rings = rings_per_36 * n * n / 36
    n_rings = max(1, int(mean_rings) + (1 if rng.random() < mean_rings - int(mean_rings) else 0))
    for _ in range(n_rings):
        for _try in range(30):
            r, c = rng.randint(1, n - 3), rng.randint(1, n - 3)
            rc = _ring_cars(rng, n, r, c, rng.randrange(8))
            cells = {cl for cs, _ in rc for cl in cs}
            if cells & taken:
                continue
            new = []
            for cs, h in rc:
                cs = sorted(cs)
                if rng.random() < 0.3:      # extend backward into a truck
                    tail = min(cs, key=lambda q: q[0] * h[0] + q[1] * h[1])
                    nb = (tail[0] - h[0], tail[1] - h[1])
                    if 0 <= nb[0] < n and 0 <= nb[1] < n and nb not in taken and nb not in cells:
                        cs = sorted(cs + [nb])
                        cells.add(nb)
                new.append(_car_from_cells(cs, h, n))
            ok, tc, ts = True, list(cars), list(start)
            for car, p in new:
                if not _lane_ok(tc, ts, car, p):
                    ok = False
                    break
                tc.append(car)
                ts.append(p)
            if not ok:
                continue
            cars, start = tc, ts
            taken |= cells
            break
    # random cars up to the target density
    target_cells = density * n * n
    tries = 0
    while len(taken) < target_cells and tries < 2000:
        tries += 1
        L = 3 if rng.random() < p_truck else 2
        horiz = rng.random() < 0.5
        line = rng.randrange(n)
        p = rng.randrange(n - L + 1)
        cells = {(line, p + k) if horiz else (p + k, line) for k in range(L)}
        if cells & taken:
            continue
        ds = [d for d in (1, -1) if _lane_ok(cars, start, Car(horiz, line, L, d), p)]
        if not ds:
            continue
        cars.append(Car(horiz, line, L, rng.choice(ds)))
        start.append(p)
        taken |= cells
    order = list(range(len(cars)))
    rng.shuffle(order)
    return Board([cars[i] for i in order], [start[i] for i in order], n)


def lower_bound(b):
    """Free-road bound: every car drives straight out as if alone. No plan can cost less."""
    return sum(b.dist(i, p) for i, p in enumerate(b.start))


# ---- bank files ------------------------------------------------------------------------------
# Seed of board k of each registered split at width N. Seed ranges never overlap, so no board is in two splits.
SEEDS = {
    "train": lambda n, k: k if n == 6 else 2 * 10**7 + 10**5 * n + k,
    "val": lambda n, k: 3 * 10**7 + 10**5 * n + k,
    "test2": lambda n, k: 4 * 10**7 + 10**5 * n + k,
    "test3": lambda n, k: 5 * 10**7 + 10**5 * n + k,
}


def work(args):
    n, seed = args
    b = scaled_board(random.Random(seed), n)
    for k in range(8):
        r = rollout(b, make_noisy_greedy(0.3), random.Random(seed * 7 + k), T=16 * n)
        if r["success"]:
            return seed, b, r["cost"]
    return seed, None, None


def save(path, n, recs):
    recs = [r for r in recs if r[1] is not None]
    K = max(len(b.cars) for _, b, _ in recs)
    B = len(recs)
    f = {k: np.zeros((B, K), np.int16) for k in ("horiz", "line", "length", "d", "start")}
    f["start"][:] = -1
    f["length"][:] = 2
    f["d"][:] = 1
    for i, (_, b, _) in enumerate(recs):
        for k, c in enumerate(b.cars):
            f["horiz"][i, k], f["line"][i, k], f["length"][i, k], f["d"][i, k] = int(c.horiz), c.line, c.length, c.d
        f["start"][i, :len(b.cars)] = b.start
    np.savez_compressed(path, **f, n=np.int32(n), n_cars=np.array([len(b.cars) for _, b, _ in recs], np.int32),
                        lb=np.array([lower_bound(b) for _, b, _ in recs], np.float32),
                        seed=np.array([s for s, _, _ in recs], np.int64),
                        noisy_cost=np.array([c for _, _, c in recs], np.float32))
    return B, K
