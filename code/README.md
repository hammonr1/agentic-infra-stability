# Week 8 — extreme cases

Four hypotheses about how the code should behave at the edges, each turned into a
prediction, run on many random cities, and given a verdict.

```bash
python week8_extreme.py --quick     # 200 cities + 4 LP cities, about a minute, CPU
python week8_extreme.py             # 2,000 cities + 24 LP cities, CPU, ~2 min
./run_2xa6000.sh                    # two shards, one per GPU, 100,000 cities + 48 LP cities
./run_2xa6000.sh --quick            # check the two-shard plumbing first
CITIES=400000 LP_CITIES=96 ./run_2xa6000.sh
```

Requires NumPy and SciPy. PyTorch with CUDA is optional: it moves the batched
linear solves and simulations to the GPU. The LPs (SciPy/HiGHS) and the eigenvalue
cross-checks always run on the CPU. The report header names the backend each shard
used; a start-up self-test compares GPU and NumPy results and falls back to NumPy if
they disagree. **The GPU path was not exercised when this package was built** (no
PyTorch on the build machine); the NumPy path and the two-shard merge were.

Keep the three `.py` files together; `week8_extreme.py` imports Weeks 4 and 5.

| Test | Hypothesis | Verdict in the reference run |
|---|---|---|
| T1 | loosening the target `alpha_bar` admits more authority, never above the true limit; impossible targets are refused | holds |
| T2 | the Week 1 2x2 city: code equals pencil | holds (3.3e-15) |
| T3 | agents cut off from the city cannot cause a cascade | holds if the agent network is stable alone |
| T4 | more backup / less chatter never reduces safe authority; approved designs pass plug-back | holds for a fixed design; fails for the Week 5 joint design, holds once authority is the objective and witnesses are inherited; plug-back 0 failures |

`expected_output_cpu.txt` is the full output of `python week8_extreme.py`.
Results are written to `results/week8_extreme.json` (and `results/shard_*.npz` for
the two-GPU run). Violation counts that are 0 in the reference run should stay 0 at
any city count; nonzero counts scale with the number of cities.
