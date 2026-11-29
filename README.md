# Vibration Trend Classification and Onset Estimation

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun)
[![competition](https://img.shields.io/badge/competition-u--quick--pika--95--7579--vibration--trend--classification--8b5c2a08-green)](https://make.fun)
[![python](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org)

Entry for the [Vibration Trend Classification and Onset Estimation](https://make.fun) bounty
(`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`, $20 USDC, winner-takes-all).

## What it does

Reads an irregularly sampled vibration series (JSON: `timestamps`, `values`) and
classifies its baseline trend, estimating the onset of any change:

- `sustained_rise` — baseline keeps rising through the end (linear, accelerating, two-stage, or decelerating)
- `step_stable` — baseline moves to a persistent higher plateau (abrupt, across an inactive period, or along a finite ramp)
- `spike_recovery` — a multi-reading, multi-day elevation that peaks and then recovers toward the earlier baseline
- `no_change` — baseline essentially unchanged (negligible drift; temporary effects alone are not changes)
- `insufficient_data` — rules A/B/C (too few active readings, active span < 14 days, or a clear upward departure only in the last 2–5 readings within 7 days of the end)

## Method

All analysis is in log-amplitude space using actual timestamps (never assumes regular sampling):

1. **Active/inactive split** — inactive floor readings are separated from active readings by the largest log-gap in the lower values, accepted only when the lower cluster is far below the median, interleaved in time with active readings, or strongly separated from the upper cluster's median (so a low pre-step plateau is not mistaken for floor).
2. **Glitch removal** — isolated readings far from both neighbouring medians (while the neighbours agree) are dropped; glitches still count as active timestamps for rules A/B.
3. **Spike test** — departure events are tested for a peak (window-3 median) followed by recovery, with a near-peak plateau requirement that separates real spikes from decaying restart transients.
4. **Rise vs step** — a grid search compares a two-mean step model against a continuous piecewise-linear rise model; the rise onset is the median of three bend estimators (log-space two-line, raw-space two-line, piecewise-linear bend), which is robust when any single estimator is pulled away by a two-stage or concave rise.
5. **Rule C** is checked before the grid search so a tail-only departure cannot be fitted as a fake rise.

Deterministic (no randomness, no time, no unstable ordering), standard library only, ~0.3 s on a 30,000-point series (cap 1.2 s per case).

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads every `.in` file in the input dir, writes a one-line JSON `{"label": ..., "onset_time": ...}` to the matching `.out` file.

## Dev results

8/8 public examples pass the reference checker; 19/19 additional synthetic cases (rules B/C, ramps, two-stage rises, partial-recovery spikes, restart transients, recurring levels, glitches, floor-majority series) pass.
