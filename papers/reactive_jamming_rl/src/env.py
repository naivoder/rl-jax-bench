"""Reactive energy-detector jammer of Sagduyu et al., arXiv 2510.02265 (2025), in JAX.

One link, N channels (N = 1 is the paper's Secs. III-IV, N = 2 its Sec. V). The jammer senses its
channel with an energy detector whose threshold depends on its previous outcome (eqs. 1, 2, 10, 11).
All task quantities live in a Params pytree of arrays, so several settings can be stacked and vmapped.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

K = 100                      # power levels P_k = k / K, k = 0..K
MODS = jnp.array([2, 4, 8, 16, 32, 64], jnp.float32)
REWARD_SHANNON, REWARD_QAM = 0, 1


class Params(NamedTuple):
    h_tj: jnp.ndarray        # transmitter -> jammer gain
    h_jr: jnp.ndarray        # jammer -> receiver gain
    h_tr: jnp.ndarray
    tau_low: jnp.ndarray
    tau_high: jnp.ndarray
    sigma_j2: jnp.ndarray    # detector noise; 0 gives the deterministic rule with a fair-coin tie
    p_i: jnp.ndarray         # jamming power
    sigma_r2: jnp.ndarray
    p_stay: jnp.ndarray      # p in eq. 10 (after a jam)
    q_stay: jnp.ndarray      # q in eq. 10 (after no jam)
    n_ch: jnp.ndarray        # active channels (1 or 2)


class State(NamedTuple):
    c_j: jnp.ndarray         # jammer channel
    tau_high: jnp.ndarray    # 1 if the current threshold is tau_high
    t: jnp.ndarray


def paper_params(h_tj=0.5, sigma_j2=0.0, n_ch=1, p=0.8, q=0.2, tau_low=0.2, tau_high=0.4):
    """Table I values; h_jr follows the paper's two jammer positions (h_tj 0.5 <-> h_jr 1.0)."""
    h_tj = jnp.asarray(h_tj, jnp.float32)
    h_jr = jnp.where(h_tj > 0.75, 0.5, 1.0).astype(jnp.float32)
    f = lambda x: jnp.asarray(x, jnp.float32) + 0.0 * h_tj
    return Params(h_tj, h_jr, f(1.0), f(tau_low), f(tau_high), f(sigma_j2), f(100.0), f(0.1),
                  f(p), f(q), (jnp.asarray(n_ch) + 0 * h_tj).astype(jnp.int32))


def geometry_gains(x):
    """Jammer at (x, 1), transmitter (0, 0), receiver (1, 0), path-loss exponent 2."""
    return 1.0 / (x ** 2 + 1.0), 1.0 / ((1.0 - x) ** 2 + 1.0)


def reset(params, tau_high=0):
    z = jnp.zeros_like(params.n_ch)
    return State(c_j=z, tau_high=z + tau_high, t=z)


def n_actions(n_ch=1, n_mod=1):
    return n_ch * (K + 1) * n_mod


def decode(a, n_mod=1):
    """Action index -> (channel, power index, modulation index)."""
    m = a % n_mod
    k = (a // n_mod) % (K + 1)
    c = a // (n_mod * (K + 1))
    return c, k, m


def qfunc(x):
    return 0.5 * jax.scipy.special.erfc(x / jnp.sqrt(2.0))


def ber_qam(m, sinr):
    """Assumed BER (paper does not give one): BPSK Q(sqrt(2g)); M > 2 the square-QAM symbol-error
    approximation 4(1 - 1/sqrt(M)) Q(sqrt(3g/(M-1))), capped at 1."""
    bpsk = qfunc(jnp.sqrt(2.0 * sinr))
    qam = 4.0 * (1.0 - 1.0 / jnp.sqrt(m)) * qfunc(jnp.sqrt(3.0 * sinr / (m - 1.0)))
    return jnp.where(m <= 2, bpsk, jnp.minimum(qam, 1.0))


def rate(sinr, m, reward_type):
    shannon = jnp.log2(1.0 + sinr)
    qam = jnp.log2(m) * (1.0 - ber_qam(m, sinr))
    return jnp.where(reward_type == REWARD_SHANNON, shannon, qam)


def detect(key, power, params, tau, n_samples=1):
    """Energy detection (eq. 1) by sampling the statistic; sigma_j2 = 0 gives the rule below eq. 2."""
    k1, k2 = jax.random.split(key)
    s2 = jnp.maximum(params.sigma_j2, 1e-30)
    lam = n_samples * power * params.h_tj / s2
    z = jax.random.normal(k1, (2 * n_samples,))
    stat = (z[0] + jnp.sqrt(lam)) ** 2 + jnp.sum(z[1:] ** 2)
    noisy = stat > tau / s2
    e = power * params.h_tj
    tie = jnp.abs(e - tau) <= 1e-6 * jnp.maximum(tau, 1e-12)
    clean = jnp.where(tie, jax.random.bernoulli(k2, 0.5), e > tau)
    return jnp.where(params.sigma_j2 > 0, noisy, clean)


def step(key, state, action, params, n_mod=1, reward_type=REWARD_SHANNON, n_samples=1):
    """One slot. Returns (next_state, d, reward, rx_power).

    d is the paper's discrete state (the transmission was jammed); rx_power is eq. 12.
    """
    kd, kc, km = jax.random.split(key, 3)
    c_t, k, mi = decode(action, n_mod)
    power = k.astype(jnp.float32) / K
    m = jnp.where(n_mod == 1, 2.0, MODS[mi])
    tau = jnp.where(state.tau_high == 1, params.tau_high, params.tau_low)
    same = c_t == state.c_j
    d = same & detect(kd, power, params, tau, n_samples)
    interf = jnp.where(d, params.h_jr * params.p_i, 0.0)
    sinr = params.h_tr * power / (interf + params.sigma_r2)
    r = rate(sinr, m, reward_type)
    rx = params.h_tr * power + interf + params.sigma_r2
    # eqs. 10-11; with one channel the jammer always stays and tau follows eq. 2
    stay_p = jnp.where(d, params.p_stay, params.q_stay)
    stay = (params.n_ch == 1) | jax.random.bernoulli(kc, stay_p)
    c_next = jnp.where(stay, state.c_j, (state.c_j + 1 + jax.random.randint(km, (), 0, jnp.maximum(params.n_ch - 1, 1))) % params.n_ch)
    tau_next = jnp.where(stay, d, ~d).astype(jnp.int32)
    nxt = State(c_j=c_next.astype(jnp.int32), tau_high=tau_next, t=state.t + 1)
    return nxt, d.astype(jnp.int32), r, rx


step_batch = jax.jit(jax.vmap(step, in_axes=(0, 0, 0, 0, None, None, None)), static_argnums=(4, 5, 6))
