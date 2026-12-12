"""Exact expected rewards of the single-channel jammer (eqs. 1-2, 5, 7) for fixed transmit actions.

A setting is a dict with h_tj, h_jr, tau_low, tau_high, sigma_j2. The jammer's state is its
threshold (0 = low, 1 = high), which equals the previous jam indicator, i.e. the published state.
"""
import numpy as np
from scipy.stats import ncx2

K = 100
POW = np.arange(K + 1) / K
P_I, S_R2 = 100.0, 0.1


def pd(tau, power, h, s2, n=1):
    power = np.asarray(power, float)
    if s2 == 0:
        e = power * h
        tie = np.abs(e - tau) <= 1e-6 * tau
        return np.where(tie, 0.5, (e > tau).astype(float))
    return ncx2.sf(tau / s2, 2 * n, n * power * h / s2)


def rate(power, jammed, h_jr):
    return np.log2(1 + power / (jammed * h_jr * P_I + S_R2))


MODS = np.array([2, 4, 8, 16, 32, 64.0])


def ber_qam(m, g):
    """Same assumed BER as env.ber_qam."""
    from scipy.stats import norm
    bpsk = norm.sf(np.sqrt(2 * g))
    qam = np.minimum(4 * (1 - 1 / np.sqrt(m)) * norm.sf(np.sqrt(3 * g / (m - 1))), 1.0)
    return np.where(m <= 2, bpsk, qam)


def rate_qam(power, jammed, h_jr):
    """(n_mod, n_power) throughput log2(M)(1 - BER) of eq. 7."""
    g = power / (jammed * h_jr * P_I + S_R2)
    return np.log2(MODS)[:, None] * (1 - ber_qam(MODS[:, None], np.asarray(g)[None, :]))


def fixed_per_step(task, power_idx, H=200, mod_idx=None):
    """Expected reward per slot of a fixed power (and modulation) over an episode of H slots.

    The episode starts in the low-threshold state. mod_idx None is the Shannon reward of Sec. III;
    an index into MODS is the throughput of eq. 7.
    """
    pw = POW[power_idx]
    pj = np.array([pd(task["tau_low"], pw, task["h_tj"], task["sigma_j2"]),
                   pd(task["tau_high"], pw, task["h_tj"], task["sigma_j2"])])
    if mod_idx is None:
        rj, rc = rate(pw, 1, task["h_jr"]), rate(pw, 0, task["h_jr"])
    else:
        rj = rate_qam(np.array([pw]), 1, task["h_jr"])[mod_idx, 0]
        rc = rate_qam(np.array([pw]), 0, task["h_jr"])[mod_idx, 0]
    r = pj * rj + (1 - pj) * rc
    d0, d1, tot = 1.0, 0.0, 0.0
    for _ in range(H):
        tot += d0 * r[0] + d1 * r[1]
        d0, d1 = d0 * (1 - pj[0]) + d1 * (1 - pj[1]), d0 * pj[0] + d1 * pj[1]
    return tot / H
