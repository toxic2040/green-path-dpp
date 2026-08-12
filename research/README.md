# Bridge checkpoint application replay

## Charter

- **Falsifiable question:** does the two-boundary Green-kernel design give a
  useful randomized fixed-budget checkpoint law on a real scheduled route?
- **Anchor:** BART GTFS `stop_times.txt`, SHA-256
  `5104c8d2e91b535ac2fc419293ea41de0d6b0b42022189adca19bc32798db2ff`,
  feed version 72; exact enumeration is independent of the sampler.
- **Expected outcome (intuition):** determinant weighting should reduce long
  uncovered intervals relative to a uniform fixed-size subset while retaining
  randomization and exact exposure probabilities.
- **Kill criteria:** any law, partition, or marginal mismatch; or no reduction
  in both expected maximum gap and expected squared-gap sum.

## Frozen replay

The bounded case is BART trip `1842246`, from `W40-3` at 05:24 to `E30-2`
at 07:15. The trip has 29 timed events, 27 interior candidates, a 6,660-second
horizon, and a five-checkpoint budget. All 80,730 candidate subsets were
enumerated exactly with one serial `python3.14t` process:

```bash
PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
python3.14t -B research/benchmark_bart_checkpoints.py \
  --stop-times /home/toxic2040/work/archive/datasets/external_data/bart_gtfs/stop_times.txt \
  --trip-id 1842246 --k 5 --seed 7 \
  --output research/bart_checkpoint_benchmark_v1.json
```

The byte-for-byte output is
[`bart_checkpoint_benchmark_v1.json`](bart_checkpoint_benchmark_v1.json),
SHA-256
`d7cc7c7503b88d53b590a215c2a9b4aece8d96922cf1d49c5dbc8ddfdec32950`.

## Result

The expectation hit.

| law | expected maximum gap | expected sum of squared gaps |
| --- | ---: | ---: |
| bridge k-DPP | 2,190.397 s | 10,062,554.762 s² |
| uniform k-subset | 2,545.730 s | 11,639,175.117 s² |

The implementation partition matched the independent enumeration exactly.
The 27 exact inclusion probabilities summed to 5; they ranged from about
0.1210 to 0.2505. The deterministic maximum-determinant control had gaps
`[1020, 1200, 1140, 1080, 1080, 1140]` seconds and remains the right control
when randomization is unnecessary.

This is one frozen trip, not an operational BART policy or a broad empirical
performance claim. The useful result is narrower: on this real irregular time
grid, the exact randomized bridge design improved both declared coverage
metrics over uniform sampling and retained exact audit weights.
