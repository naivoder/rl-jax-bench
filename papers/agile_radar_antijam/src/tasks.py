"""Task samplers. Every sampler maps a key to an env.Task (vmap over keys for a batch)."""
import jax

import env as E

# Validation and test tasks come from different keys.
VAL_SEED, TEST_SEED = 1_000_003, 2_000_003


def paper_sampler(sched):
    """The paper setting of schedule `sched`: phase 0, k = last I-run, M = 8. Deterministic."""
    return lambda k: E.paper_task(sched)


def random_phase_sampler(sched):
    """Paper parameters with a uniformly random initial phase of the jamming pattern (Sec. IV-C4, Table VI)."""
    return lambda k: E.paper_task(sched, jax.random.randint(k, (), 0, E.PATL[sched]))
