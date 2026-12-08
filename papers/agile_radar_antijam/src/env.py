"""Frequency-agile cognitive radar vs. an intercept-then-jam self-protection jammer (Chen and Liu, IEEE Sensors J. 2026).

Pure JAX. One pulse = one decision. Action = 4 subpulse frequency indices in {0..5} (flat index in [0, 1296),
subpulse n = digit n in base 6, n = 0 least significant). The jammer follows an I/T (intercept / transmit) schedule
from the paper's Table II at the pulse level (MPJ) or the subpulse level (SPJ). At a T unit it jams from the
frequencies it intercepted:
  - estimation set S = the last k intercepted units (k = 0: the most recent run of consecutive I units, Fig. 4)
  - all of S the same frequency -> spot jamming (SJ) on it
  - span of S coverable by the barrage (|f - center| <= 1 channel = 500 MHz) -> barrage jamming (BJ) centered on S
  - otherwise BJ on the 3-channel window holding the most intercepted entries of the last M units (ties: lowest)
The paper leaves k and M open; the paper setting here is k = 0 (latest run) and M = 8 units.
Every task parameter is an array leaf of `Task`, so a vmapped batch can mix jammers.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

NF, NSUB, NA = 6, 4, 6 ** 4          # 1 GHz agile band / 200 MHz -> 6 freqs; 4 subpulses; |A| = K^N
T_CPI = 64                           # 64 pulses per CPI = one episode (Table III: T_env = 64)
PATLEN = 40                          # max pattern length in units (SPJ_4: 10 pulses x 4 subpulses)
MEMLEN = 64                          # intercept buffer entries

# Table II. 1 = I (intercept), 0 = T (transmit).
_MPJ = ["IITT", "IIITTT", "IIIITTTT", "IITTIIITTT"]
_SPJ = [["ITTT", "IITT", "ITTT", "ITIT"],
        ["ITTT", "ITTT", "IITT", "IITT", "ITIT", "ITIT"],
        ["ITTT", "ITTT", "IITT", "IITT", "IIIT", "IIIT", "ITIT", "ITIT"],
        ["ITTT", "ITTT", "IITT", "IITT", "IIIT", "IIIT", "ITIT", "ITIT", "ITIT", "ITIT"]]
NAMES = [f"MPJ_{i+1}" for i in range(4)] + [f"SPJ_{i+1}" for i in range(4)]


def _pat_table():
    pats = [s for s in _MPJ] + ["".join(p) for p in _SPJ]
    P = np.zeros((8, PATLEN), np.int32)
    L = np.zeros(8, np.int32)
    for i, s in enumerate(pats):
        P[i, :len(s)] = [c == "I" for c in s]
        L[i] = len(s)
    return jnp.asarray(P), jnp.asarray(L)


PAT, PATL = _pat_table()
IS_SPJ = jnp.array([0, 0, 0, 0, 1, 1, 1, 1], jnp.int32)

# Link budget (Table I, eqs. 4-7). The unjammed SJNR is 3.13 dB (Tables IV/V, the level reached with no jamming); the
# noise is set to give exactly that on every carrier. Jamming: P_J G_J G_R lambda^2/(4 pi R)^2 over the echo power
# with 13 dB pulse-compression gain (B T = 10 MHz x 2 us = 20) -> J/S = 41.8 dB before spectral dilution
# rho = B_R / B_J (SJ 20 MHz, BJ 500 MHz).
SNR_DB = 3.13
JSR_DB = 41.8
FREQS_GHZ = 15.5 + 0.2 * jnp.arange(6)
B_R, B_SJ, B_BJ = 10.0, 20.0, 500.0
C_HALF = 1                           # barrage half-width in channels (500 MHz over 200 MHz steps)
# Echo reading (Task.rd). 0 (default, used for every result here): every carrier has the same unjammed SJNR, 3.13 dB,
# as Tables IV/V report. 1: eqs. 4-5 taken literally with lambda = c / f_m, so echo and jamming both scale with
# (16 GHz / f)^2 and the observed SJNR depends on the radar's own carrier.
# Reward (eqs. 10-12). The paper does not print the weights or the threshold Gamma.
W_AJ, W_FA, GAMMA_DB = 1.0, 0.5, 0.0


class Task(NamedTuple):
    sched: jnp.ndarray       # int, 0..7 (Table II)
    phase: jnp.ndarray       # int, unit offset into the pattern
    k: jnp.ndarray           # int, 0 = last I-run (Fig. 4), else last k intercepted units
    M: jnp.ndarray           # int, memory window in intercepted units
    rd: jnp.ndarray = 0      # int, echo reading (see above)


class State(NamedTuple):
    t: jnp.ndarray           # pulse counter
    mf: jnp.ndarray          # [MEMLEN] intercepted freq (-1 empty), newest at index 0
    mo: jnp.ndarray          # [MEMLEN] intercept ordinal of each entry
    n_int: jnp.ndarray       # intercepted units so far
    run0: jnp.ndarray        # ordinal of the first unit of the latest I-run
    prev_sym: jnp.ndarray    # symbol of the previous unit (1 = I)


def paper_task(sched, phase=0, reading=0):
    """The paper setting for schedule `sched` (phase 0, k = last run, M = 8, flat echo reading)."""
    return Task(jnp.int32(sched), jnp.int32(phase), jnp.int32(0), jnp.int32(8), jnp.int32(reading))


def reset(task: Task):
    return State(jnp.int32(0), -jnp.ones(MEMLEN, jnp.int32), jnp.zeros(MEMLEN, jnp.int32), jnp.int32(0),
                 jnp.int32(1), jnp.int32(0))


def decode(a):
    return jnp.stack([(a // 6 ** n) % 6 for n in range(NSUB)], -1).astype(jnp.int32)


def encode(f):
    return sum(f[..., n] * 6 ** n for n in range(NSUB))


def _jam_decision(task, st, n_int):
    """Returns (on, kind 0=SJ/1=BJ, center) from the intercept buffer."""
    valid = st.mf >= 0
    sel_run = st.mo >= st.run0
    sel_k = st.mo > n_int - task.k
    inS = valid & jnp.where(task.k == 0, sel_run, sel_k)
    anyS = inS.any()
    f = st.mf
    fmin = jnp.where(inS, f, 99).min()
    fmax = jnp.where(inS, f, -99).max()
    same = fmin == fmax
    cover = (fmax - fmin) <= 2 * C_HALF
    mid = (fmin + fmax) // 2
    inM = valid & (st.mo > n_int - task.M)
    cnt = jnp.stack([jnp.sum(inM & (jnp.abs(f - ctr) <= C_HALF)) for ctr in range(NF)])
    best = jnp.argmax(cnt)                                     # ties -> lowest center
    kind = jnp.where(same, 0, 1)
    center = jnp.where(same, fmin, jnp.where(cover, mid, best))
    return anyS, kind, center


def sub_decision(task, st, n):
    """Jammer's situation at subpulse n of pulse st.t: (sym, new_unit, on, kind, center); on = jams this unit."""
    spj = IS_SPJ[task.sched]
    unit = jnp.where(spj == 1, st.t * NSUB + n, st.t)
    sym = PAT[task.sched, (unit + task.phase) % PATL[task.sched]]
    new_unit = (spj == 1) | (n == 0)
    anyS, kind, center = _jam_decision(task, st, st.n_int)
    return sym, new_unit, anyS & (sym == 0), kind, center


def is_hit(on, kind, center, fn):
    return on & jnp.where(kind == 0, fn == center, jnp.abs(fn - center) <= C_HALF)


def sub_step(task, st, n, fn):
    """Subpulse n with frequency fn -> st', sjnr_dB, hit."""
    sym, new_unit, on, kind, center = sub_decision(task, st, n)
    hit = is_hit(on, kind, center, fn)
    rho = jnp.where(kind == 0, B_R / B_SJ, B_R / B_BJ)
    j = 10 ** (JSR_DB / 10) * rho * hit
    g = jnp.where(task.rd == 1, (16.0 / FREQS_GHZ[fn]) ** 2, 1.0)        # lambda^2 factor, eqs. 4-5
    sjnr = 10 * jnp.log10(10 ** (SNR_DB / 10) * g / (j * g + 1.0))
    is_i = sym == 1
    start_run = is_i & new_unit & (st.prev_sym == 0)
    n_int2 = st.n_int + (is_i & new_unit).astype(jnp.int32)
    run0 = jnp.where(start_run, n_int2, st.run0)
    mf = jnp.where(is_i, jnp.roll(st.mf, 1).at[0].set(fn), st.mf)
    mo = jnp.where(is_i, jnp.roll(st.mo, 1).at[0].set(n_int2), st.mo)
    prev = jnp.where(new_unit, sym, st.prev_sym)
    return st._replace(mf=mf, mo=mo, n_int=n_int2, run0=run0, prev_sym=prev), sjnr, hit


def finish(st, f, sjnr, jam):
    s_t = sjnr.mean()                                       # pulse SJNR = mean of the subpulse SJNRs in dB
    I_t = jam.any().astype(jnp.float32)
    phi = (s_t >= GAMMA_DB).astype(jnp.float32)
    u = jnp.sum(jnp.stack([jnp.any(f == q) for q in range(NF)]))
    theta = jnp.where(u == 1, 0.0, -u / NSUB)
    r = W_AJ * phi + W_FA * theta
    info = dict(sjnr=s_t, jam=jam.sum(), u=u, f=f)
    return st._replace(t=st.t + 1), jnp.stack([s_t, I_t]), r, info


def step(task: Task, st: State, a):
    """One pulse. Returns st', obs [2] = (SJNR_t dB, I_t), reward, info dict."""
    f = decode(a)
    sj, jm = [], []
    for n in range(NSUB):
        st, s_, h_ = sub_step(task, st, n, f[n])
        sj.append(s_); jm.append(h_)
    return finish(st, f, jnp.stack(sj), jnp.stack(jm))


def rollout_fixed(task, actions):
    """Run a fixed action sequence (for tests)."""
    def f(st, a):
        st, o, r, info = step(task, st, a)
        return st, (o, r, info["jam"])
    return jax.lax.scan(f, reset(task), actions)[1]


def hop_count(fs):
    """fs [T, 4] -> number of frequency changes between consecutive subpulses (paper HopNum)."""
    flat = fs.reshape(-1)
    return jnp.sum(flat[1:] != flat[:-1])
