Average over the six test tasks (Fig. 9, M = 3), GMA mean ± SE over 5 training seeds:

| Quantity | Paper | slots 300-2000 | last 500 slots |
|---|---|---|---|
| GMA zero-shot (no update) | ~0.755 | 0.747 ± 0.010 | 0.749 ± 0.010 |
| GMA few-shot (Fig. 5 schedule) | ~0.791 | 0.762 ± 0.007 | 0.763 ± 0.007 |
| Optimal | ~0.792 | 0.793 | 0.793 |
| DLMA from scratch | ~0.662 | 0.735 | 0.774 |

Per task, last 500 slots (the paper's 500-slot average at slot 2000), mean ± SE over seeds / runs:

| Task | GMA paper | GMA few-shot | GMA zero-shot | DLMA paper | DLMA (10 runs) | Optimal paper | Optimal |
|---|---|---|---|---|---|---|---|
| TDMA(4) | ~1.000 | 0.942 ± 0.027 | 0.874 ± 0.047 | ~0.78 | 0.994 ± 0.001 | ~1.000 | 1.000 |
| q-ALOHA(0.8) | ~0.800 | 0.793 ± 0.002 | 0.789 ± 0.004 | ~0.70 | 0.794 ± 0.001 | ~0.800 | 0.799 |
| FW-ALOHA(2) | ~0.667 | 0.652 ± 0.006 | 0.663 ± 0.002 | ~0.59 | 0.657 ± 0.001 | ~0.667 | 0.668 |
| EB-ALOHA(3) | ~0.845 | 0.840 ± 0.003 | 0.839 ± 0.003 | ~0.75 | 0.842 ± 0.001 | ~0.845 | 0.848 |
| TDMA(2)+q-ALOHA(0.1) | ~0.880 | 0.822 ± 0.017 | 0.796 ± 0.023 | ~0.68 | 0.859 ± 0.002 | ~0.900 | 0.905 |
| TDMA(3)+q-ALOHA(0.6) | ~0.540 | 0.530 ± 0.003 | 0.535 ± 0.003 | ~0.47 | 0.499 ± 0.002 | ~0.540 | 0.539 |

Dynamic run (Fig. 6), mean over the last 500 slots of each 2,000-slot segment:

| Segment | Optimal | GMA (16 updates per change) | GMA zero-shot | DLMA |
|---|---|---|---|---|
| TDMA(4) | 1.000 | 0.988 | 0.874 | 0.994 |
| TDMA(2)+q(0.1) | 0.898 | 0.804 | 0.785 | 0.886 |
| TDMA(3)+q(0.2) | 0.800 | 0.732 | 0.629 | 0.787 |
| FW(2) | 0.666 | 0.662 | 0.660 | 0.660 |

(The segment values average the per-slot curve over streams and seeds; the paper prints no numbers for Fig. 6.)

The eight training tasks (2,000 slots, slots 300-2000), mean ± SE over seeds:

| Task | GMA few-shot | GMA zero-shot | Optimal |
|---|---|---|---|
| TDMA(1) | 0.946 ± 0.020 | 0.949 ± 0.021 | 1.000 |
| TDMA(5) | 0.985 ± 0.010 | 0.956 ± 0.039 | 1.000 |
| TDMA(9) | 0.986 ± 0.004 | 0.994 ± 0.002 | 1.000 |
| q-ALOHA(0.1) | 0.891 ± 0.001 | 0.893 ± 0.002 | 0.903 |
| q-ALOHA(0.7) | 0.682 ± 0.004 | 0.672 ± 0.006 | 0.700 |
| FW-ALOHA(3) | 0.570 ± 0.005 | 0.566 ± 0.008 | 0.668 |
| FW-ALOHA(4) | 0.618 ± 0.008 | 0.618 ± 0.010 | 0.703 |
| EB-ALOHA(2) | 0.750 ± 0.011 | 0.741 ± 0.013 | 0.779 |
