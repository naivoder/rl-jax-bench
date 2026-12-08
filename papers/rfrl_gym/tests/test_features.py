"""The mission settings and the target's label reach every deep learner's input."""
import jax.numpy as jnp
import numpy as np

import agents as AG
import env as E
import scenarios as S


def test_descriptor_and_label_in_features():
    t = E.task_from_scenario(S.PUBLISHED["S1"])
    tk = E.stack([t, dict(t, jam=0, target=0)])
    true = jnp.zeros((2, E.C_MAX), jnp.int32).at[:, 3].set(1)
    x = AG.features(tk, true)
    assert x.shape[-1] == AG.F_OBS
    assert not np.allclose(x[0], x[1])                       # jam vs dsa differ
    per = np.asarray(x[0, :E.C_MAX * (2 + AG.NLAB)]).reshape(E.C_MAX, -1)
    assert per[3, 1] == 1 and per[3, 2] == 1                  # occupied + classify label 1 on channel 3
    tail = np.asarray(x[0, -(2 + E.N_MAX):])
    assert tail[0] == 1 and tail[1] == 1 and tail[2] == 1     # jam, classify, target one-hot = label 1
