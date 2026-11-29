# Vibration Trend Classification and Onset Estimation

[![Competition](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Alim-14-code/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Alim-14-code/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A Python (standard library only) entry for the
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
bounty. Given an irregularly sampled vibration amplitude series, it
classifies the trend and estimates when the change began.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Each `.in` file is one UTF-8 JSON line,
`{"timestamps": [...elapsed days...], "values": [...amplitudes...]}`,
and each matching `.out` file is one UTF-8 JSON line,
`{"label": ..., "onset_time": ...}`.

## Labels

- `sustained_rise` — the baseline keeps rising through the end
  (linear, accelerating, two-stage, or slowing but still rising)
- `step_stable` — a persistent higher plateau (abrupt, across an
  inactive period, or a finite ramp)
- `spike_recovery` — a genuine multi-reading, multi-day elevation
  that peaks and then recovers toward the earlier baseline
- `no_change` — essentially unchanged, including negligible drift;
  temporary effects alone do not count
- `insufficient_data` — rules A (<15 active readings), B (active
  span <14 days), or C (a clear departure only at the very end,
  2–5 elevated readings inside 7 days)

## Method

All work is done in log space, because the amplitudes span orders
of magnitude and the changes are multiplicative.

1. **Floor split** — inactive "floor" readings (a low cluster
   interleaved in time with the active readings) are separated
   with large log gaps plus an Otsu split, gated on the lower
   cluster being at most 0.35x the active median and on time
   evidence (interleaving, overlap, or a spanning lower cluster).
2. **Rules A/B** take precedence over any shape.
3. **Glitches** — isolated readings far from their neighbours are
   ignored for the curve but kept for counts and spans.
4. **Departure** — binned medians are compared with the opening
   baseline; a departure is significant when it exceeds both
   0.14 log units and 3.5x the bin-to-bin scatter (capped at 0.30).
5. **Onset** — the first sustained elevation near the coarse change
   point, judged against the significance threshold and the
   point-to-point noise. For a gradual rise the onset is pulled
   back: by back-extrapolating a clean slow exponential rise, or
   by walking back to the last reading still at baseline (a flat
   plateau just before the trigger counts as baseline, so a
   pre-rise excursion does not drag the onset back to the series
   start).
6. **Shape** — spike (peak then ≥60% recovery, genuine multi-day
   run, restart transients excluded), step vs rise (end-slope
   gain, material and significant against the residual scatter).

## Tests

- Kit dev cases: **8/8** pass with the reference checker
  (`node examples/reference/checker/main.ts`).
- 25 synthetic cases mimicking the generator (linear / exponential /
  two-stage / slowing rises, abrupt / ramp / across-gap / overshoot
  steps, small and post-gap spikes, weekly cycles, floor stretches,
  restart transients, glitches, rules A/B/C, ambiguous tails):
  **25/25** pass.
- Deterministic: two runs on the same inputs write identical bytes.
- Full 8-case run takes ~0.05 s (cap is 1.2 s per case).

## License

MIT — see [LICENSE](LICENSE).
