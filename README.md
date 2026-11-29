# Vibration Trend Classification and Onset Estimation

A detector that classifies a vibration amplitude series into one of
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or
`insufficient_data`, and estimates the onset time of a confirmed change.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

`main.py` reads one JSON line `{"timestamps": [...], "values": [...]}` per
`.in` file in the input directory and writes one JSON line
`{"label": ..., "onset_time": ...}` per matching `.out` file.
Python 3.13 standard library only; deterministic; well under the
1.2 s per-case time cap.

## Method

All analysis runs in the log10-amplitude domain:

1. **Floor split** — low inactive (floor) readings are separated from
   active readings by a gap analysis on sorted log values, guarded so a
   genuine time-separated step is never mistaken for a floor.
2. **Glitch removal** — a reading is dropped only if it deviates from
   both its preceding and following time-window medians, so step edges
   survive.
3. **Cycle removal** — a Lomb-Scargle-style periodogram over trial
   periods 0.7–7 days finds daily/weekly operating cycles; a strong,
   modest-amplitude cycle is fitted and removed.
4. **Change-point scan** — for every candidate onset, the median of the
   raw values in the 14 days before is compared with the median in the
   14 days after (extending to 28 days only when starved, and only
   across level-continuous gaps).
5. **Onset refinement** — a four-model kink fit (step / anchored-line
   rise / 7- or 14-day ramp / spike plateau) around the scan's change
   point, plus a sharp-jump snap for two-stage steps, and a
   flat-model comparison guard that rejects correlated-noise wandering.
6. **Classification** — from pre / post / peak / end levels plus a
   Theil–Sen slope of the late post-onset segment (a sustained rise
   keeps climbing, a step plateaus, a spike recovers).
7. **Insufficient-data rules** — rules A/B/C and the confirmation
   requirements (6 readings / 10 days before, 7 readings / 14 days
   after onset) are applied exactly as the competition states them.

## Validation

- All 8 provided dev examples classified correctly with onsets within
  1.6 days of ground truth (dev-1: 43.65 vs 42.09; dev-4: 74.15 vs
  74.09; dev-6: 51.04 vs 50.99; dev-7: 38.99 vs 38.99).
- 22/30 on a self-generated 30-case synthetic suite (rises, steps,
  spikes, no-change, insufficient-data, with floor readings, cycles,
  glitches, gaps and recurring levels), scored with the checker's
  onset-bracketing rule. The remaining failures are slow-rise onset
  lateness and false positives under deliberately harsher
  auto-correlated noise than the dev examples show.

## License

MIT — see `LICENSE`.
