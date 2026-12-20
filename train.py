"""Train the shared policy with PPO (the paper's Methods: "A shared policy trained with PPO").

Every car runs the same network; all cars share one team reward: at every step the team receives -0.1 times the
fraction of the board's cars still on the board, so the undiscounted return is -0.1 x cost / cars. PPO with GAE
(discount 0.99, lambda 0.95), clip 0.2, Adam (lr 3e-4, eps 1e-5), gradient-norm clip 0.5, entropy bonus 0.01, value
loss weight 0.5, 4 epochs per update. Each update plays `--boards` boards in parallel for `--rollout` steps (an episode
that ends is replaced by a fresh random training board), then makes 4 passes over the 8192 board-steps in minibatches
of `--minibatch` board-steps. Training horizon T = 8 N.

The networks of record were trained in two stages (seed k = 0..4, both architectures):
  stage 1: python train.py --arch tree --train banks/train_n6.npz --val banks/val_n6.npz,banks/val_n16.npz \
           --seed k --out runs/tree_6x6_s{k}
  stage 2: python train.py --arch tree --train banks/train_n16.npz --val banks/val_n16.npz,banks/val_n24.npz,banks/val_n32.npz \
           --init runs/tree_6x6_s{k}/final.npz --grad_accum 8 --eval_first --seed k --out runs/tree_s{k}
(see scripts/train_all.sh). Stage 2 sums each minibatch gradient over 8 micro-batches so that it fits in 6 GB of GPU
memory; this gives the same gradient up to float rounding. --eval_first reproduces the original stage-2 script, which
also evaluated at update 1; because every in-training evaluation draws one random key from the training stream, it
changes the sampled trajectory (not the method), and is kept so the same seeds give the same runs.

In-training evaluation (every --eval_every updates and at the end) plays each --val bank with sampled actions and logs
the cost ratio; it never feeds back into training. Outputs in --out: config.json, log.jsonl (one line per update),
checkpoints u{update}.npz at evaluation points and final.npz.
"""
import argparse
import json
import os
import time

import numpy as np
import jax
import jax.numpy as jnp
import optax

from gridlock import checkpoints
from gridlock.evaluation import TMUL, evaluate_bank
from gridlock.jax_env import Env, load_bank
from gridlock.networks import make_net

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--arch", required=True, choices=["tree", "conv"])
p.add_argument("--train", required=True, help="training bank (.npz)")
p.add_argument("--val", default="", help="comma-separated validation banks for in-training evaluation (logging only)")
p.add_argument("--init", default="", help="start from this checkpoint (.npz), e.g. the stage-1 network")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--updates", type=int, default=150)
p.add_argument("--boards", type=int, default=256, help="boards played in parallel per update")
p.add_argument("--rollout", type=int, default=32, help="steps per board per update")
p.add_argument("--minibatch", type=int, default=1024, help="board-steps per minibatch")
p.add_argument("--grad_accum", type=int, default=1, help="micro-batches per minibatch gradient (memory only)")
p.add_argument("--epochs", type=int, default=4)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--ent", type=float, default=0.01)
p.add_argument("--eval_every", type=int, default=50)
p.add_argument("--eval_first", action="store_true", help="also evaluate after update 1 (stage 2 of the paper)")
p.add_argument("--out", required=True)
args = p.parse_args()

GAMMA, LAM, CLIP, VF, RSCALE = 0.99, 0.95, 0.2, 0.5, 0.1
net = make_net(args.arch)


def build(path, key, opt):
    bank, N = load_bank(path)
    Btot, K = bank["start"].shape
    env = Env(N, K)
    T = TMUL * N
    E, MB, L, ACC = args.boards, args.minibatch, args.rollout, args.grad_accum
    v_inputs = jax.vmap(lambda st: env.inputs(st, T))

    def reset(key):
        return env.state_of(bank, jax.random.randint(key, (), 0, Btot))

    def env_step(st, a, key):
        onboard = st["pos"] >= 0
        newpos, ev = env.move(st, a)
        r = -onboard.sum() / st["n"] * RSCALE
        t = st["t"] + 1
        cost = st["cost"] + onboard.sum()
        done = jnp.all(newpos < 0) | (t >= T)
        info = dict(done=done, success=jnp.all(newpos < 0), ratio=cost / bank["lb"][st["board"]])
        nst = dict(st, pos=newpos, t=t, cost=cost)
        nst = jax.tree_util.tree_map(lambda x, y: jnp.where(done, y, x), nst, reset(key))
        return nst, r, onboard, info

    v_step = jax.vmap(env_step)
    envs = jax.vmap(reset)(jax.random.split(key, E))

    @jax.jit
    def rollout(params, envs, key):
        def stepf(carry, _):
            envs, key = carry
            key, ka, kr = jax.random.split(key, 3)
            X, rot, cell = v_inputs(envs)
            lg, v = net.apply(params, X, rot, cell)
            a = jax.random.categorical(ka, lg)
            logp = jnp.take_along_axis(jax.nn.log_softmax(lg), a[..., None], -1)[..., 0]
            envs, r, dec, info = v_step(envs, a, jax.random.split(kr, E))
            return (envs, key), (X, rot, cell, a, logp, v, r, dec, info["done"], info)
        (envs, key), tr = jax.lax.scan(stepf, (envs, key), None, L)
        X, rot, cell = v_inputs(envs)
        _, v_last = net.apply(params, X, rot, cell)
        return envs, key, tr, v_last

    @jax.jit
    def update(params, opt_state, tr, v_last, key):
        X, rot, cell, a, logp_old, v_old, r, dec, done, _ = tr

        def g(carry, x):
            adv_n, v_n = carry
            r_t, v_t, d_t = x
            nt = 1.0 - d_t.astype(jnp.float32)
            adv = r_t + GAMMA * v_n * nt - v_t + GAMMA * LAM * nt * adv_n
            return (adv, v_t), adv
        _, adv = jax.lax.scan(g, (jnp.zeros_like(v_last), v_last), (r, v_old, done), reverse=True)
        ret = adv + v_old
        fl = lambda x: x.reshape((-1,) + x.shape[2:])
        X, rot, cell, a, logp_old, adv, ret, dec = map(fl, (X, rot, cell, a, logp_old, adv, ret, dec))
        dec = dec.astype(jnp.float32)            # 1 for cars on the board at that step (only they take decisions)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = X.shape[0]
        nmb = max(1, n // MB)
        mb = n // nmb

        if ACC == 1:                             # stage 1: the plain PPO loss on the whole minibatch
            def loss_fn(params, idx):
                lg, v = net.apply(params, X[idx], rot[idx], cell[idx])
                lp_all = jax.nn.log_softmax(lg)
                lp = jnp.take_along_axis(lp_all, a[idx][..., None], -1)[..., 0]
                ratio = jnp.exp(lp - logp_old[idx])
                A = adv[idx][:, None]
                w = dec[idx]
                pg = -jnp.minimum(ratio * A, jnp.clip(ratio, 1 - CLIP, 1 + CLIP) * A)
                pg = (pg * w).sum() / jnp.maximum(w.sum(), 1)
                ent = (-(jnp.exp(lp_all) * lp_all).sum(-1) * w).sum() / jnp.maximum(w.sum(), 1)
                vl = ((v - ret[idx]) ** 2).mean()
                return pg + VF * vl - args.ent * ent, (pg, vl, ent)

            def mbf(carry, idx):
                params, opt_state = carry
                (_, aux), gr = jax.value_and_grad(loss_fn, has_aux=True)(params, idx)
                upd, opt_state = opt.update(gr, opt_state, params)
                return (optax.apply_updates(params, upd), opt_state), aux
        else:                                    # stage 2: the same loss, summed over ACC micro-batches
            micro = mb // ACC

            def parts(params, idx):
                lg, v = net.apply(params, X[idx], rot[idx], cell[idx])
                lp_all = jax.nn.log_softmax(lg)
                lp = jnp.take_along_axis(lp_all, a[idx][..., None], -1)[..., 0]
                ratio = jnp.exp(lp - logp_old[idx])
                A = adv[idx][:, None]
                w = dec[idx]
                pg = -jnp.minimum(ratio * A, jnp.clip(ratio, 1 - CLIP, 1 + CLIP) * A)
                ent = -(jnp.exp(lp_all) * lp_all).sum(-1)
                return (pg * w).sum(), (ent * w).sum(), ((v - ret[idx]) ** 2).sum()

            def mbf(carry, idx):
                params, opt_state = carry
                wtot = jnp.maximum(dec[idx].sum(), 1)

                def lossn(p, i):
                    pg_s, ent_s, vl_s = parts(p, i)
                    pg_m, ent_m, vl_m = pg_s / wtot, ent_s / wtot, vl_s / mb
                    return pg_m + VF * vl_m - args.ent * ent_m, jnp.stack([pg_m, vl_m, ent_m])

                def acc(c, i):
                    gr, aux = jax.grad(lossn, has_aux=True)(params, i)
                    return (jax.tree_util.tree_map(jnp.add, c[0], gr), c[1] + aux), None
                zero = (jax.tree_util.tree_map(jnp.zeros_like, params), jnp.zeros(3))
                (gr, aux), _ = jax.lax.scan(acc, zero, idx[: micro * ACC].reshape(ACC, micro))
                upd, opt_state = opt.update(gr, opt_state, params)
                return (optax.apply_updates(params, upd), opt_state), (aux[0], aux[1], aux[2])

        def epoch(carry, k):
            params, opt_state = carry
            perm = jax.random.permutation(k, n)[: mb * nmb].reshape(nmb, mb)
            return jax.lax.scan(mbf, (params, opt_state), perm)
        (params, opt_state), aux = jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, args.epochs))
        return params, opt_state, jax.tree_util.tree_map(lambda x: x[-1].mean(), aux)

    X0, r0, c0 = env.inputs(env.state_of(bank, 0), T)
    return dict(N=N, E=E, L=L, rollout=rollout, update=update, envs=envs, sample_input=(X0[None], r0[None], c0[None]))


def train():
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(f"{args.out}/config.json", "w"), indent=1)
    key = jax.random.PRNGKey(args.seed)
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(args.lr, eps=1e-5))
    key, k = jax.random.split(key)
    sg = build(args.train, k, opt)
    key, k1 = jax.random.split(key)
    params = net.init(k1, *sg["sample_input"])          # drawn even with --init, to keep the random stream fixed
    if args.init:
        params, arch = checkpoints.load(args.init)
        assert arch == args.arch, (arch, args.arch)
        params = jax.tree_util.tree_map(jnp.asarray, params)
    opt_state = opt.init(params)
    vals = [t for t in args.val.split(",") if t]
    log = open(f"{args.out}/log.jsonl", "w")
    print(f"N = {sg['N']}: {sg['E']} boards x {sg['L']} steps per update, minibatch {args.minibatch} board-steps, "
          f"gradient accumulation {args.grad_accum}", flush=True)
    t0 = time.time()
    steps = 0
    for u in range(1, args.updates + 1):
        sg["envs"], key, tr, v_last = sg["rollout"](params, sg["envs"], key)
        key, ku = jax.random.split(key)
        params, opt_state, (pg, vl, ent) = sg["update"](params, opt_state, tr, v_last, ku)
        steps += sg["E"] * sg["L"]
        info = tr[-1]
        d = np.asarray(info["done"])
        rec = dict(update=u, N=sg["N"], board_steps=steps, time=round(time.time() - t0, 1), entropy=float(ent),
                   vloss=float(vl))
        if d.sum():                              # episodes that ended during this update's rollout
            rec.update(train_success=float(np.asarray(info["success"])[d].mean()),
                       train_ratio_lb=float(np.asarray(info["ratio"])[d].mean()))
        if u % args.eval_every == 0 or u == args.updates or (args.eval_first and u == 1):
            key, ke = jax.random.split(key)
            rec["eval"] = {}
            msg = []
            for path in vals:
                r = evaluate_bank(net, params, path, [1.0], passes=1, key_fn=lambda _: ke)["1.0"]
                rec["eval"][path] = {"sample": dict(ratio_lb=r["ratio_lb"], success=r["success"])}
                msg.append(f"{os.path.basename(path)} {r['ratio_lb']:.3f}/{r['success']:.3f}")
            print(f"[{u:4d}] {rec['time']:6.0f}s entropy {rec['entropy']:.3f} | training boards cost ratio "
                  f"{rec.get('train_ratio_lb', float('nan')):.2f} success {rec.get('train_success', float('nan')):.2f}"
                  " | validation (sampled) cost ratio / success: " + "  ".join(msg), flush=True)
            checkpoints.save(f"{args.out}/u{u}.npz", jax.device_get(params), args.arch)
        log.write(json.dumps(rec) + "\n")
        log.flush()
    checkpoints.save(f"{args.out}/final.npz", jax.device_get(params), args.arch)


if __name__ == "__main__":
    train()
