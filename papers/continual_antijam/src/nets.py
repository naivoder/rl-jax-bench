"""The paper's DQN network (Sec. IV): fully connected, 6 weight layers (5 hidden of 256 ReLU units and a linear
output); input = the current levels of the N channels; output = one Q-value per action."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from env import N

H = 256
LAYERS = 6


def init_mlp(key, n_out):
    dims = [N] + [H] * (LAYERS - 1) + [n_out]
    ks = jax.random.split(key, len(dims) - 1)
    return dict(mlp=[dict(W=jax.random.normal(k, (i, o)) * jnp.sqrt(2.0 / i), b=jnp.zeros(o))
                     for k, i, o in zip(ks, dims[:-1], dims[1:])])


def mlp_q(p, x):
    layers = p["mlp"]
    for l in layers[:-1]:
        x = jax.nn.relu(x @ l["W"] + l["b"])
    return x @ layers[-1]["W"] + layers[-1]["b"]
