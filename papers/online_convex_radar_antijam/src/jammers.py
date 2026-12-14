"""The paper's three jammers (Sec. V-B, V-C)."""
from __future__ import annotations

import numpy as np

from .env import NA, POW


def _pattern(digs):
    return int(np.dot(digs, POW))


def paper_jammer(kind):
    """kind in {"stat", "smsp", "snj"}. Returns the jammer dict read by `env.jam_j` / `env.NpJammer`."""
    p = np.zeros(NA, np.float32)
    if kind == "stat":
        p[_pattern([0, 0, 1, 1])] = 0.2
        p[_pattern([0, 0, 0, 0])] = 0.4
        p[_pattern([1, 1, 1, 1])] = 0.4
    else:
        p[0] = 1.0
    return dict(kind=np.int32({"stat": 0, "smsp": 1, "snj": 2}[kind]), stat_p=p,
                smsp_d=np.array([2, 2, 1, 1], np.int32), smsp_p=np.array([0, 2, 0, 2], np.int32),
                snj_D=np.int32(2), snj_p=np.float32(0.7))
