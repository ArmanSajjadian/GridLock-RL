"""Label every failed run of a network on a bank split by what went wrong (the paper's Section 5.4, "Failures on the
final test set", and Table 6). Evaluation only.

    python failure_kinds.py CHECKPOINT SRC.json OUT.json --split test3 --eps 0,0.05 [--sizes 6,8]

SRC.json is evaluate.py's output for the same checkpoint and split; it says which runs failed. Each failed run is
replayed with the same random key (its whole chunk of boards is re-run, as in evaluate.py), the replay is checked to
reproduce the recorded success flag and cost, and the failure is labelled from the last quarter of the episode
(steps 12N..16N). Kinds, first match wins:
  persistent contest  some pair of remaining cars bumps over the same cell on >= half the last-quarter steps
  blocking cycle      the blocking graph (who waits for whom) at the last step has a cycle
  still progressing   at least one car exits in the last quarter
  dithering           a remaining car with an open road ahead reverses direction >= 4 times in the last quarter
  frozen              a remaining car with an open road ahead does not move at all in the last quarter
  other
The rules were fixed before any final-test run was replayed. score.py prints the counts of Table 6.
"""
import argparse
import json

import numpy as np
import jax
import jax.numpy as jnp

from gridlock import checkpoints
from gridlock.evaluation import TMUL, chunk_size
from gridlock.jax_env import Env, load_bank
from gridlock.networks import make_net

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("checkpoint")
ap.add_argument("src", help="evaluate.py output for this checkpoint")
ap.add_argument("out")
ap.add_argument("--split", default="test3")
ap.add_argument("--eps", default="0.0,0.05", help="play modes to replay, as keyed in SRC.json (0.0, 0.05)")
ap.add_argument("--sizes", default="", help="only these widths (default: all in SRC.json)")
A = ap.parse_args()
params, arch = checkpoints.load(A.checkpoint)
net = make_net(arch)
src = json.load(open(A.src))["res"]
eps_list = [str(float(e)) for e in A.eps.split(",")]
only_sizes = A.sizes.split(",") if A.sizes else None


def make_eps_eval_traj(env, bank, T, T_feat):
    v_inputs = jax.vmap(lambda st: env.inputs(st, T_feat))
    v_move = jax.vmap(env.move)

    def run(params, ids, key, eps):
        st = jax.vmap(lambda b: env.state_of(bank, b))(ids)

        def f(carry, _):
            st, key = carry
            key, k1, k2, k3 = jax.random.split(key, 4)
            onboard = st["pos"] >= 0
            X, rot, cell = v_inputs(st)
            lg, _ = net.apply(params, X, rot, cell)
            a = jnp.where(jax.random.uniform(k2, onboard.shape) < eps, jax.random.categorical(k1, lg), jnp.argmax(lg, -1))
            newpos, ev = v_move(st, a)
            st = dict(st, pos=newpos, t=st["t"] + 1, cost=st["cost"] + onboard.sum(-1))
            return (st, key), (newpos.astype(jnp.int16), a.astype(jnp.int8), ev["bump"])
        (st, _), (pos, acts, bump) = jax.lax.scan(f, (st, key), None, T)
        return dict(cost=st["cost"], success=jnp.all(st["pos"] < 0, -1), pos=pos, acts=acts, bump=bump)
    return jax.jit(run)


def classify(st, pos, acts, bump, N, T):
    """pos [T+1, K] (row 0 = start), acts [T, K], bump [T, K]."""
    nc = int(st["n"])
    q = T - T // 4
    on = pos[:, :nc] >= 0
    exits_lq = int(on[q].sum() - on[T].sum())
    hz, ln, L, d = (np.asarray(st[k])[:nc] for k in ("horiz", "line", "length", "d"))
    step = np.diff(pos[:, :nc], axis=0) * d
    step = np.where((pos[1:, :nc] < 0) | (pos[:-1, :nc] < 0), 0, step)
    flips = np.zeros(nc, int)
    for i in range(nc):
        s_ = step[q:, i][step[q:, i] != 0]
        flips[i] = int((s_[1:] != s_[:-1]).sum()) if len(s_) > 1 else 0
    P = pos[T, :nc]
    occ = {}
    for i in np.nonzero(P >= 0)[0]:
        for k in range(L[i]):
            a = P[i] + k
            occ[(ln[i], a) if hz[i] else (a, ln[i])] = int(i)
    nxt = {}
    for i in np.nonzero(P >= 0)[0]:
        ahead = P[i] + L[i] if d[i] > 0 else P[i] - 1
        if 0 <= ahead < N:
            nxt[int(i)] = occ.get((ln[i], ahead) if hz[i] else (ahead, ln[i]))
        else:
            nxt[int(i)] = "exit"
    cycles, seen = [], set()
    for i0 in nxt:
        path, i = [], i0
        while isinstance(i, int) and i not in seen and i not in path:
            path.append(i); i = nxt[i]
        if isinstance(i, int) and i in path:
            cycles.append(path[path.index(i):])
        seen.update(path)
    remaining = [int(i) for i in np.nonzero(P >= 0)[0]]
    pair_steps = {}
    for t in range(q, T):
        tg = {}
        for i in np.nonzero(bump[t, :nc])[0]:
            a = acts[t, i]
            e = pos[t, i] + L[i] if (a == 1) == (d[i] > 0) else pos[t, i] - 1
            tg.setdefault((ln[i], e) if hz[i] else (e, ln[i]), []).append(int(i))
        for who in tg.values():
            if len(who) >= 2:
                pair_steps.setdefault(tuple(sorted(who)), set()).add(t)
    pair_counts = {str(k): len(v) for k, v in pair_steps.items()}
    max_pair = max((len(v) for v in pair_steps.values()), default=0)
    open_road = [i for i in remaining if nxt[i] in (None, "exit")]
    dither = [i for i in open_road if flips[i] >= 4]
    frozen = [i for i in open_road if (pos[q:, i] == pos[T, i]).all()]
    per = None
    for p_ in range(1, T // 4):
        if all((pos[t] == pos[t - p_]).all() for t in range(T - 32, T + 1)):
            per = p_; break
    if max_pair >= (T - q) / 2:
        cls = "persistent contest"
    elif cycles:
        cls = "blocking cycle"
    elif exits_lq > 0:
        cls = "still progressing"
    elif dither:
        cls = "dithering"
    elif frozen:
        cls = "frozen"
    else:
        cls = "other"
    return dict(cls=cls, cars=nc, cars_left=len(remaining), exits_last_quarter=exits_lq,
                max_pair_bump_steps=max_pair, last_quarter_steps=T - q, contest_pairs=pair_counts,
                blocking_cycles=[len(c) for c in cycles], open_road_left=len(open_road), dithering_cars=len(dither), frozen_cars=len(frozen),
                remaining_actions_last_quarter=dict(zip(("wait", "forward", "back"),
                    np.bincount(acts[q:][:, remaining].ravel(), minlength=3).tolist())),
                state_period_last32=per, bumps_last_quarter=int(bump[q:, :nc].sum()))


out = []
for n_s, byeps in src.items():
    if only_sizes and n_s not in only_sizes:
        continue
    n = int(n_s)
    bank, N = load_bank(f"banks/{A.split}_n{n}.npz")
    B, K = bank["start"].shape
    env = Env(N, K)
    T = 16 * N
    run = make_eps_eval_traj(env, bank, T, TMUL * N)
    chunk = chunk_size(N, B)
    for e_s in eps_list:
        if e_s not in byeps:
            print(f"WARNING: eps {e_s} not in source for size {n_s} (keys {list(byeps)})", flush=True)
            continue
        rec = byeps[e_s]
        succ = np.asarray(rec["per_board_success"], float)
        cost = np.asarray(rec["per_board_cost"], float)
        for r in range(rec["passes"]):
            failed = np.nonzero(succ[r] < 1)[0]
            for s0 in sorted({int(b) // chunk * chunk for b in failed}):
                ids = np.arange(s0, min(B, s0 + chunk))
                o = run(params, jnp.asarray(ids), jax.random.fold_in(jax.random.PRNGKey(123 + r), s0), float(e_s))
                rs, rc = np.asarray(o["success"]), np.asarray(o["cost"])
                pos_all, acts_all, bump_all = np.asarray(o["pos"]), np.asarray(o["acts"]), np.asarray(o["bump"])
                for b in failed[(failed >= s0) & (failed < s0 + chunk)]:
                    j = int(b - s0)
                    st = env.state_of(bank, int(b))
                    pos = np.concatenate([np.asarray(st["pos"])[None], pos_all[:, j].astype(int)], 0)
                    r_ = dict(size=n, eps=float(e_s), pass_=r, board=int(b),
                              reproduced=bool(rs[j] == bool(succ[r, b]) and abs(float(rc[j]) - cost[r, b]) < 1e-6),
                              replay_cost=float(rc[j]), recorded_cost=float(cost[r, b]))
                    r_.update(classify(st, pos, acts_all[:, j].astype(int), bump_all[:, j].astype(bool), N, T))
                    out.append(r_)
                    print(json.dumps({k: r_[k] for k in ("size", "eps", "pass_", "board", "reproduced", "cls", "cars_left", "max_pair_bump_steps")}), flush=True)
                json.dump(dict(checkpoint=A.checkpoint, split=A.split, src=A.src, failures=out), open(A.out, "w"), indent=1)
json.dump(dict(checkpoint=A.checkpoint, split=A.split, src=A.src, failures=out), open(A.out, "w"), indent=1)
print("done", len(out), "failed runs;", sum(not x["reproduced"] for x in out), "not reproduced")
