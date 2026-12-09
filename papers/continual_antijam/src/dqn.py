"""The paper's DQN trained on its jammer environments in sequence (Sec. IV), in its three variants (No pretraining,
Pretrained, PackNet), and Scenario 1 (Fig. 1). Online per-step DQN with a replay buffer and a target network;
epochs end at game over (3 collisions in the last 10 slots) or after MAXS slots.

Quantities the paper does not give (values chosen here): gamma, replay size, batch size, target sync period,
epsilon schedule, Huber loss, AdamW weight decay, PackNet pruning fraction and number of retraining steps, and
the number of slots in an epoch. See the README.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

import env as E
import nets

LR = 0.01                   # the paper's AdamW learning rate
WD = 0.01
GAMMA = 0.9
BUF = 10000
BATCH = 64
SYNC = 200
MAXS = 100
EPS_MIN = 0.1
EPS_DECAY = 0.995
PRUNE = 0.5
RETRAIN = 1000
VARIANTS = ("nopre", "pre", "packnet")


def stream(i, name=()):
    """A PRNG key stream: key i folded with each label of `name` (a string or a sequence of integers)."""
    k = jax.random.PRNGKey(i)
    for c in name:
        k = jax.random.fold_in(k, c if isinstance(c, int) else ord(c))
    return k


# arbitrary integer labels of the seed streams (training: stream 1, evaluation: stream 3)
SEQ_STREAM = (65, 49)       # the sequence Env 1 -> Env 2 -> Env 3
S1_STREAM = (83, 49)        # Scenario 1


def masked(p, owner, upto):
    """Weights owned by tasks 1..upto plus free weights (owner 0) if upto < 0 means 'all'."""
    keep = jax.tree_util.tree_map(lambda o: (o >= 1) & (o <= upto) | (upto < 0), owner)
    return dict(mlp=[dict(W=l["W"] * k, b=l["b"]) for l, k in zip(p["mlp"], keep)])


def opt_fn(lr=LR):
    return optax.chain(optax.clip_by_global_norm(10.0), optax.adamw(lr, weight_decay=WD))


def reward_s1(lv_next, a):
    """Scenario 1: action = channel, +1 without collision, -1 otherwise."""
    return jnp.where(jnp.asarray(E.COLLIDE)[lv_next[a]], -1.0, 1.0)


def train_task(p, owner, task_id, task, key, n_epochs, n_out, s1=False, lr=LR):
    """Train on one task for n_epochs epochs. owner: per-weight task id (0 = free); only free weights and (for
    task 1) biases are trained. Returns params, the final carry (replay buffer etc.) and per-step logs."""
    nsteps = n_epochs * MAXS
    opt = opt_fn(lr)
    trainable = dict(mlp=[dict(W=(o == 0).astype(jnp.float32), b=jnp.float32(task_id <= 1) * jnp.ones_like(l["b"]))
                          for o, l in zip(owner, p["mlp"])])

    def q(pp, x):
        return nets.mlp_q(pp, x)   # free weights are part of the forward pass while a task trains

    def env_reset(k):
        t = dict(task, ph=jax.random.randint(k, (), 0, 1 << 16) % task["P"])
        st, obs = E.reset(t)
        return t, st, obs

    def env_step(t, st, a):
        if s1:
            s = st["s"] + 1
            lv = E.levels(t, s)
            r = reward_s1(lv, a)
            st2 = dict(s=s, lv=lv)
            return st2, jnp.asarray(E.LEVELS)[lv], r, jnp.asarray(E.COLLIDE)[lv[a]]
        return E.step(t, st, a)

    k0, key = jax.random.split(key)
    t0, st0, obs0 = env_reset(k0)
    c0 = dict(p=p, tp=p, os=opt.init(p), t=t0, st=st0, obs=obs0, win=jnp.zeros(10, jnp.int32),
              ep=jnp.int32(0), es=jnp.int32(0), g=jnp.int32(0), n=jnp.int32(0),
              bo=jnp.zeros((BUF, E.N)), ba=jnp.zeros(BUF, jnp.int32), br=jnp.zeros(BUF), bo2=jnp.zeros((BUF, E.N)),
              bd=jnp.zeros(BUF), i=jnp.int32(0))

    def f(c, inp):
        k1, k2, k3, k4 = jax.random.split(inp, 4)
        active = c["ep"] < n_epochs
        eps = jnp.maximum(EPS_MIN, EPS_DECAY ** c["i"].astype(jnp.float32))
        qv = q(c["p"], c["obs"])
        a = jnp.where(jax.random.uniform(k1) < eps, jax.random.randint(k2, (), 0, n_out), qv.argmax()).astype(jnp.int32)
        st2, obs2, r, col = env_step(c["t"], c["st"], a)
        win = jnp.concatenate([c["win"][1:], col.astype(jnp.int32)[None]])
        over = win.sum() >= 3
        es = c["es"] + 1
        end = over | (es >= MAXS)
        j = c["n"] % BUF
        c = dict(c, bo=c["bo"].at[j].set(c["obs"]), ba=c["ba"].at[j].set(a), br=c["br"].at[j].set(r),
                 bo2=c["bo2"].at[j].set(obs2), bd=c["bd"].at[j].set(over.astype(jnp.float32)),
                 n=c["n"] + active.astype(jnp.int32))
        size = jnp.minimum(c["n"], BUF)
        idx = jax.random.randint(k3, (BATCH,), 0, jnp.maximum(size, 1))

        def loss(pp):
            qs = jnp.take_along_axis(q(pp, c["bo"][idx]), c["ba"][idx][:, None], -1)[:, 0]
            y = c["br"][idx] + GAMMA * (1 - c["bd"][idx]) * q(c["tp"], c["bo2"][idx]).max(-1)
            return optax.huber_loss(qs, jax.lax.stop_gradient(y)).mean()
        gr = jax.grad(loss)(c["p"])
        gr = jax.tree_util.tree_map(lambda g_, m: g_ * m, gr, trainable)
        up, os2 = opt.update(gr, c["os"], c["p"])
        up = jax.tree_util.tree_map(lambda u, m: u * m, up, trainable)
        do = active & (size >= BATCH)
        p2 = jax.tree_util.tree_map(lambda a_, b_: jnp.where(do, a_, b_), optax.apply_updates(c["p"], up), c["p"])
        os2 = jax.tree_util.tree_map(lambda a_, b_: jnp.where(do, a_, b_), os2, c["os"])
        g = c["g"] + do.astype(jnp.int32)
        tp = jax.tree_util.tree_map(lambda a_, b_: jnp.where(do & (g % SYNC == 0), a_, b_), p2, c["tp"])
        tr, str_, obsr = env_reset(k4)
        t_n = jax.tree_util.tree_map(lambda a_, b_: jnp.where(end, a_, b_), tr, c["t"])
        st_n = jax.tree_util.tree_map(lambda a_, b_: jnp.where(end, a_, b_), str_, st2)
        obs_n = jnp.where(end, obsr, obs2)
        log = dict(r=r, col=col, ep=c["ep"], active=active)
        keep = lambda new, old: jax.tree_util.tree_map(lambda a_, b_: jnp.where(active, a_, b_), new, old)
        c = dict(c, p=p2, os=os2, tp=tp, g=g, t=keep(t_n, c["t"]), st=keep(st_n, c["st"]),
                 obs=keep(obs_n, c["obs"]), win=keep(jnp.where(end, 0, win), c["win"]),
                 ep=c["ep"] + (end & active).astype(jnp.int32), es=keep(jnp.where(end, 0, es), c["es"]),
                 i=c["i"] + active.astype(jnp.int32))
        return c, log
    c, logs = jax.lax.scan(f, c0, jax.random.split(key, nsteps))
    return c["p"], c, logs


def prune(p, owner, task_id):
    """PackNet: in each layer keep the largest PRUNE fraction of the free weights for this task, zero the rest."""
    newp, newo = [], []
    for l, o in zip(p["mlp"], owner):
        free = o == 0
        mag = jnp.where(free, jnp.abs(l["W"]), -1.0)
        nfree = free.sum()
        k = jnp.floor(nfree * (1 - PRUNE)).astype(jnp.int32)
        thr = jnp.sort(mag.reshape(-1))[::-1][jnp.maximum(k - 1, 0)]
        keep = free & (mag >= thr) & (k > 0)
        newo.append(jnp.where(keep, task_id, o))
        newp.append(dict(W=jnp.where(free & ~keep, 0.0, l["W"]), b=l["b"]))
    return dict(mlp=newp), newo


def retrain(p, owner, task_id, c, key, lr=LR):
    """A few gradient steps on the task's own replay buffer, updating only this task's weights; free weights
    are masked out of the forward pass."""
    opt = opt_fn(lr)
    trainable = dict(mlp=[dict(W=(o == task_id).astype(jnp.float32), b=jnp.zeros_like(l["b"]))
                          for o, l in zip(owner, p["mlp"])])
    size = jnp.minimum(c["n"], BUF)

    def fwd(pp):
        return masked(pp, owner, task_id)

    def body(carry, k):
        pp, os_, tp = carry
        idx = jax.random.randint(k, (BATCH,), 0, size)

        def loss(q_):
            qs = jnp.take_along_axis(nets.mlp_q(fwd(q_), c["bo"][idx]), c["ba"][idx][:, None], -1)[:, 0]
            y = c["br"][idx] + GAMMA * (1 - c["bd"][idx]) * nets.mlp_q(fwd(tp), c["bo2"][idx]).max(-1)
            return optax.huber_loss(qs, jax.lax.stop_gradient(y)).mean()
        gr = jax.tree_util.tree_map(lambda g_, m: g_ * m, jax.grad(loss)(pp), trainable)
        up, os_ = opt.update(gr, os_, pp)
        up = jax.tree_util.tree_map(lambda u, m: u * m, up, trainable)
        return (optax.apply_updates(pp, up), os_, tp), None
    (p, _, _), _ = jax.lax.scan(body, (p, opt.init(p), p), jax.random.split(key, RETRAIN))
    return p


def epoch_means(logs):
    """Per-epoch mean reward and success rate from per-step logs [S]."""
    r, col, ep, act = (np.asarray(logs[k]) for k in ("r", "col", "ep", "active"))
    ep, r, col = ep[act], r[act], col[act]
    n = np.bincount(ep)
    return np.bincount(ep, r) / np.maximum(n, 1), 1 - np.bincount(ep, col) / np.maximum(n, 1), n


def run_sequence(seed, variant, n_epochs, tasks_seq, n_out=E.NA, lr=LR):
    """variant: 0 nopre, 1 pre, 2 packnet. Returns per-task logs and the parameter sets (after each task:
    `latest`, and for PackNet the masked network `m<k>` of each task k so far)."""
    key = jax.random.fold_in(stream(1, SEQ_STREAM), seed)
    p = nets.init_mlp(jax.random.fold_in(key, 100), n_out)
    owner = [jnp.zeros(l["W"].shape, jnp.int32) for l in p["mlp"]]
    pn = variant == 2
    outs = []
    params = {}
    for ti, task in enumerate(tasks_seq, start=1):
        kt = jax.random.fold_in(key, ti)
        fresh = nets.init_mlp(jax.random.fold_in(kt, 7), n_out)
        p = jax.tree_util.tree_map(lambda a, b: jnp.where((variant == 0) & (ti > 1), a, b), fresh, p)
        own_in = [jnp.where(pn, o, 0) for o in owner]
        p, c, logs = train_task(p, own_in, jnp.where(pn, ti, 1), task, jax.random.fold_in(kt, 1), n_epochs, n_out, lr=lr)
        outs.append(logs)
        pp, oo = prune(p, owner, ti)
        pp = retrain(pp, oo, ti, c, jax.random.fold_in(kt, 2), lr=lr)
        p = jax.tree_util.tree_map(lambda a, b: jnp.where(pn, a, b), pp, p)
        owner = [jnp.where(pn, a, b) for a, b in zip(oo, owner)]
        params[ti] = dict(latest=jax.tree_util.tree_map(lambda a, b: jnp.where(pn, a, b), masked(p, owner, ti), p),
                          **{f"m{k}": masked(p, owner, k) for k in range(1, ti + 1)})
    return outs, params


def eval_frozen(p, task, key, n_ep=100, eps=0.0, n_out=E.NA):
    """Frozen network, the paper's epochs (game over or MAXS slots), random phase. Mean of per-epoch means."""
    def one(k):
        k1, k2 = jax.random.split(k)
        t = dict(task, ph=jax.random.randint(k1, (), 0, 1 << 16) % task["P"])

        def pol(obs, kk):
            q = nets.mlp_q(p, obs)
            ka, kb = jax.random.split(kk)
            return jnp.where(jax.random.uniform(ka) < eps, jax.random.randint(kb, (), 0, n_out), q.argmax()).astype(jnp.int32)
        ro = E.rollout(t, k2, pol, MAXS)
        m, end = E.game_over_metric(ro["r"], ro["col"])
        return m, ro["r"].mean(), end
    m, mf, end = jax.vmap(one)(jax.random.split(key, n_ep))
    return m.mean(), mf.mean(), end.mean()
