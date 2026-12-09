"""Per-slot observation tokens for the agent's history window.

Slot token (6 numbers): one-hot previous action (2), one-hot previous observation (3), previous reward (1).
History index h in 0..4 is the (action, observation) pair of Table I (env.obs_index); NOTOK means "no history yet".
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

L = 20          # history length (slots)
TOK = 6
NOTOK = 5       # token index meaning "no history yet"


def token(hidx):
    """hidx in 0..4 (env.obs_index) or NOTOK -> (6,)."""
    a = (hidx >= 3).astype(jnp.int32)
    o = jnp.where(hidx >= 3, hidx - 2, hidx)
    v = jnp.concatenate([jax.nn.one_hot(a, 2), jax.nn.one_hot(o, 3), (o == 1).astype(jnp.float32)[..., None]], -1)
    return jnp.where((hidx == NOTOK)[..., None], 0.0, v)
