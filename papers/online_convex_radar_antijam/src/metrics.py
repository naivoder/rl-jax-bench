"""The paper's Table II metric."""
from __future__ import annotations

import numpy as np

from .env import sinr_db, THRESH_DB


def pulses_to_hold(mean_rew, w=10, thresh_db=THRESH_DB):
    """Pulses until the trial-mean SINR (trailing mean over w pulses) holds >= 3 dB to the end of the segment.
    Returns the count of pulses (1-based end of the first qualifying window), or None if it never holds."""
    m = np.asarray(mean_rew, np.float64)
    if len(m) < w:
        w = max(1, len(m))
    sm = np.convolve(m, np.ones(w) / w, mode="valid")          # sm[i] = mean(m[i:i+w])
    ok = sinr_db(sm) >= thresh_db
    bad = np.where(~ok)[0]
    if len(bad) == 0:
        return w
    if bad[-1] == len(ok) - 1:
        return None
    return int(bad[-1] + 1 + w)
