| Scenario | Method | Paper (Fig. 2, slot 1000) | This reproduction (mean ± SE over 100 runs) | Batches (mean ± SE over 5 batches of 100 runs) | Verdict |
|---|---|---|---|---|---|
| markov | SAA | ~3200 | 4110 ± 60 | 4150 ± 21 | HIGHER (+28 %) |
| markov | OBW | ~450 | 112 ± 2 | 108 ± 1 | LOWER (-75 %) |
| markov | DP-OCO | ~700 | 610 ± 16 | 604 ± 6 | MATCH (-13 %) |
| markov | MOCO | ~230 | 178 ± 4 | 176 ± 1 | MATCH (-23 %) |
| adv | SAA | ~5400 | 8041 ± 4 | 8035 ± 2 | HIGHER (+49 %) |
| adv | OBW | ~5000 | 5607 ± 2 | 5607 ± 2 | MATCH (+12 %) |
| adv | DP-OCO | ~4250 | 4226 ± 4 | 4225 ± 1 | MATCH (-1 %) |
| adv | MOCO | ~430 | 456 ± 5 | 455 ± 2 | MATCH (+6 %) |

Counter scenario with the counter updated by the same-slot action (`--immediate`), seed 0, 100 runs:

| Method | Regret at slot 1000 (mean ± SE) | Paper |
|---|---|---|
| SAA | 6640 ± 5 | ~5400 |
| OBW | 3538 ± 3 | ~5000 |
| DP-OCO | 3278 ± 4 | ~4250 |
| MOCO | 3592 ± 4 | ~430 |
