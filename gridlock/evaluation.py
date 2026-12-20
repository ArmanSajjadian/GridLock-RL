"""Play a trained network on every board of a bank and return per-board costs.

Play modes (the paper's "Three ways to play a trained network") are all one formula: each car, at each step, independently takes an action
sampled from the network's probabilities with probability eps, and its most probable action otherwise.
    eps = 0     greedy play (argmax; deterministic)
    eps = 0.05  "5% action noise", the quadtree network's play mode of record
    eps = 1     sampled play, as during training
Horizon T = 16 N steps; cost of a board = sum over cars of the step at which each car left, with cars still on the
board at T charged T. The network's time input is t / (8 N), the training horizon, also at evaluation.

Random keys: pass r of a bank uses PRNGKey(123 + r), folded with the index of the first board of each chunk of
boards. Chunk sizes depend only on N, so every network sees the same keys on the same boards.
"""
import numpy as np
import jax
import jax.numpy as jnp

from gridlock.jax_env import Env, load_bank

TMUL = 8          # training horizon = TMUL * N; the network's time input is t / (TMUL * N)


def chunk_size(N, B):
    return B if N <= 16 else max(8, int(200 * 256 / (N * N)))


def make_eps_eval(net, env, bank, T, T_feat):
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
            return (st, key), None
        (st, _), _ = jax.lax.scan(f, (st, key), None, T)
        return dict(cost=st["cost"], success=jnp.all(st["pos"] < 0, -1))
    return jax.jit(run)


def evaluate_bank(net, params, path, eps_list, passes=3, key_fn=lambda r: jax.random.PRNGKey(123 + r), limit=0):
    """Returns {str(eps): dict(passes, success, failed_runs, boards_failing_any, ratio_lb, ratio_lb_board_se,
    per_board_cost [passes][B], per_board_success [passes][B])}. eps = 0 is deterministic and played once."""
    bank, N = load_bank(path)
    B, K = bank["start"].shape
    env = Env(N, K)
    run = make_eps_eval(net, env, bank, 16 * N, TMUL * N)
    chunk = chunk_size(N, B)
    Bn = min(B, limit) if limit else B
    lb = np.asarray(bank["lb"])[:Bn]
    out = {}
    for eps in eps_list:
        R = 1 if eps == 0 else passes
        costs, succ = [], []
        for r in range(R):
            key = key_fn(r)
            c, s = [], []
            for s0 in range(0, Bn, chunk):
                o = run(params, jnp.arange(s0, min(B, s0 + chunk)), jax.random.fold_in(key, s0), eps)
                c.append(np.asarray(o["cost"])); s.append(np.asarray(o["success"]))
            costs.append(np.concatenate(c)[:Bn]); succ.append(np.concatenate(s)[:Bn])
        costs, succ = np.array(costs), np.array(succ, float)
        ratio = costs / lb
        out[str(eps)] = dict(passes=R, success=float(succ.mean()), failed_runs=int((succ < 1).sum()),
                             boards_failing_any=int((succ < 1).any(0).sum()),
                             ratio_lb=float(ratio.mean()),
                             ratio_lb_board_se=float(ratio.mean(0).std(ddof=1) / np.sqrt(Bn)) if Bn > 1 else None,
                             per_board_cost=costs.tolist(), per_board_success=succ.tolist())
    return out
