# Vibration Trend Classification and Onset Estimation

Entry for make.fun's "Vibration Trend Classification and Onset Estimation"
bounty ($20, winner-take-all).

`main.py` (Python 3.13, standard library only) reads one JSON line per case
(`{timestamps, values}`) from `MAKEFUN_INPUT_DIR/<id>.in` and writes
`{label, onset_time}` to `MAKEFUN_OUTPUT_DIR/<id>.out`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

Method: log-transform, detect and remove low floor readings (largest ratio
gap below the 90th percentile, with a stationarity veto so a genuine
pre-change level is never cut as floor), flag isolated glitches, then a
two-pass persistent-departure scan with onset refinement, confirmation
counts/spans per the brief's rules A/B/C, and shape classification
(rise / step / spike / flat).
