"""Vibration trend classification and onset estimation.

Reads MAKEFUN_INPUT_DIR/<id>.in (JSON line: {"timestamps": [...],
"values": [...]}) and writes MAKEFUN_OUTPUT_DIR/<id>.out
({"label": ..., "onset_time": ...}).

Method (pure stdlib):
  1. Floor/inactive readings: the largest ratio gap in the sorted values
     below the median (needs >= 1.5x) separates a low floor cluster from
     the active operating level. Floor readings are excluded from shape
     analysis but kept for the active count/span rules.
  2. Rules A/B: <15 active readings, or active span < 14 days ->
     insufficient_data.
  3. Isolated single-reading glitches (far from both neighbours, whose
     neighbours agree) are excluded from shape analysis only.
  4. Change scan: rolling 8-reading medians on log values against a
     fixed early baseline; a candidate must persist (later readings
     stay elevated, or a spike peak with recovery at the end).
  5. Shape: spike (early post elevated, late post back at baseline),
     sustained rise (post still rising at the end; onset is the first
     clear departure from the baseline), step (post flat at a new
     level).
  6. Rule C: a clear upward departure confined to the last 2-5 active
     readings, within 7 days by the midpoint rule, with no earlier
     confirmed change -> insufficient_data. Restart transients and
     returns to an earlier high regime do not trigger it.
"""

import json
import math
import os
import sys
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


# ---------------------------------------------------------------- floor
def floor_cutoff(timestamps, values):
    """Return the value at/below which readings are floor, or None.

    The cut is the largest ratio gap in the sorted values. The search
    runs up to the 90th percentile: floor readings can be the majority
    (a long inactive stretch), which would put the median itself
    inside the floor cluster. A large stationary cluster is vetoed:
    a genuine operating level stays flat for weeks, while a floor
    level drifts (all dev floors drift 1.8-5x over the series), so a
    big flat long-lived low cluster is a pre-change level, not floor.
    """
    vs = sorted(values)
    n = len(vs)
    anchor = vs[(9 * n) // 10]
    best_r = 1.0
    best_j = -1
    for j in range(n - 1):
        if vs[j] <= 0:
            continue
        if vs[j + 1] >= anchor:
            break
        r = vs[j + 1] / vs[j]
        if r > best_r:
            best_r, best_j = r, j
    if best_r < 1.5:
        return None
    # A low cluster holding most of the readings is the operating
    # baseline, not floor, unless the separation is large: with no
    # floor readings at all, the biggest gap is the spike/step gap.
    if best_j + 1 > 0.7 * n and best_r < 2.5:
        return None
    low = [(t, x) for t, x in zip(timestamps, values) if x <= vs[best_j]]
    if len(low) >= 12:
        span = low[-1][0] - low[0][0]
        lvals = sorted(x for _, x in low)
        spread = math.log(lvals[-1] / lvals[0]) if lvals[0] > 0 else 99.0
        if span >= 20.0 and spread < 0.5:
            mt = sum(t for t, _ in low) / len(low)
            my = sum(math.log(x) for _, x in low) / len(low)
            num = sum((t - mt) * (math.log(x) - my) for t, x in low)
            den = sum((t - mt) ** 2 for t, _ in low)
            slope = num / den if den > 0 else 0.0
            if abs(slope) < 0.004:
                return None
    return vs[best_j]


# ---------------------------------------------------------------- glitch
def flag_glitches(y):
    """Isolated single readings far from both agreeing neighbours."""
    m = len(y)
    bad = [False] * m
    for i in range(1, m - 1):
        if abs(y[i - 1] - y[i + 1]) < 0.5 and \
                abs(y[i] - 0.5 * (y[i - 1] + y[i + 1])) > 0.9:
            bad[i] = True
    # Endpoints: compare against the two nearest readings.
    if m >= 3:
        if abs(y[1] - y[2]) < 0.5 and abs(y[0] - 0.5 * (y[1] + y[2])) \
                > 0.9:
            bad[0] = True
        if abs(y[m - 3] - y[m - 2]) < 0.5 and \
                abs(y[m - 1] - 0.5 * (y[m - 3] + y[m - 2])) > 0.9:
            bad[m - 1] = True
    return bad


# ---------------------------------------------------------------- helpers
def robust_sigma(y):
    """Noise scale of log values from successive differences."""
    if len(y) < 3:
        return 0.1
    diffs = sorted(abs(y[i + 1] - y[i]) for i in range(len(y) - 1))
    s = 1.4826 * median(diffs) / math.sqrt(2.0)
    return max(s, 0.02)


# ---------------------------------------------------------------- rule C
def rule_c_applies(act_t, act_y, clean_t, clean_y, thresh):
    """Tail-only departure (last 2-5 elevated active readings) -> True.

    act_* include glitches (they count for the rule's timestamps);
    clean_* exclude glitches (elevation is judged on them).
    """
    n = len(clean_y)
    if n < 8:
        return False
    base = median(clean_y[:-8])
    for tail_len in (2, 3, 4, 5):
        if n - tail_len < 6:
            continue
        tail = clean_y[n - tail_len:]
        tail_med = median(tail)
        if tail_med - base <= thresh:
            continue
        # At least two tail readings must be elevated: a single
        # glitch at the very end must not trigger this rule.
        if sum(1 for v in tail if v - base > thresh) < 2:
            continue
        # First elevated tail reading (active time) and the active
        # reading just before the departure.
        tail_t0 = clean_t[n - tail_len]
        pre_idx = [i for i, tt in enumerate(act_t) if tt < tail_t0]
        if not pre_idx:
            continue
        last_pre_t = act_t[pre_idx[-1]]
        mid = 0.5 * (last_pre_t + tail_t0)
        if act_t[-1] - mid >= 7.0:
            continue
        # A restart transient: long inactive gap right before the tail.
        gap_before = tail_t0 - last_pre_t
        if gap_before > 3.0:
            continue
        # A return to an earlier high regime: tail level matches some
        # earlier sustained level.
        earlier = clean_y[:n - tail_len]
        if earlier:
            win = 6
            for s in range(0, max(1, len(earlier) - win + 1)):
                if abs(median(earlier[s:s + win]) - tail_med) < 0.15:
                    return False
        return True
    return False


# ---------------------------------------------------------------- rise fit
def first_departure(ct, cy, base, thr, lo_idx, hi_idx, t_min=None):
    """First index whose next-5 median stays above base + thr.

    Returns the index, or None. The following 5 readings must also stay
    above base + 0.8*thr (persistence), unless the series ends first.
    A window straddling a long time gap (> 4 days between consecutive
    readings) never counts: it would mix readings from both sides of
    the gap. The search never goes earlier than t_min.
    """
    n = len(cy)

    def window_ok(i):
        if i + 5 > n:
            return False
        for j in range(i, i + 4):
            if ct[j + 1] - ct[j] > 7.0:
                return False
        return True

    for i in range(max(0, lo_idx), min(n - 4, hi_idx)):
        if t_min is not None and ct[i] < t_min:
            continue
        if not window_ok(i):
            continue
        w1 = median(cy[i:i + 5])
        if w1 - base <= thr:
            continue
        if i + 10 <= n:
            if not window_ok(i + 5):
                continue
            w2 = median(cy[i + 5:i + 10])
            if w2 - base <= thr * 0.8:
                continue
        return i
    return None


# ---------------------------------------------------------------- main
def classify(timestamps, values):
    n = len(values)
    cut = floor_cutoff(timestamps, values)
    act = [(tt, xx) for tt, xx in zip(timestamps, values)
           if cut is None or xx > cut]
    act_t = [a for a, _ in act]
    act_y = [math.log(x) for _, x in act]

    # Rules A / B (glitches count, floor readings do not).
    if len(act) < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None

    bad = flag_glitches(act_y)
    ct = [act_t[i] for i in range(len(act)) if not bad[i]]
    cy = [act_y[i] for i in range(len(act)) if not bad[i]]
    cn = len(cy)
    if cn < 10:
        return "no_change", None

    sigma = robust_sigma(cy)
    thresh = max(0.12, 2.0 * sigma)
    rise_thr = max(0.26, 2.0 * sigma)

    # Early baseline: median of the first fifth of clean readings.
    base_n = max(6, cn // 5)
    base = median(cy[:base_n])

    # Highest rolling 6-reading median (for the spike check).
    peak = None
    for j in range(0, cn - 5):
        w = median(cy[j:j + 6])
        if peak is None or w > peak:
            peak = w
    late = median(cy[-8:])

    # ---- scan for the earliest persistent departure ----------------
    # Two passes: a short window catches abrupt changes and spikes;
    # a long window catches small sustained steps that noise hides
    # in a short window. A candidate must persist (later readings
    # stay elevated, or a spike peak with recovery at the end).
    cand = None
    scan_thr = thresh
    for post_w, scan_thr in ((6, thresh),
                             (15, max(0.10, 1.5 * sigma))):
        for k in range(10, cn - post_w):
            post = median(cy[k:k + post_w])
            if post - base <= scan_thr:
                continue
            post_long = median(cy[k:min(cn, k + 20)])
            sustained = (post_long - base > scan_thr * 0.7) or \
                (late - base > scan_thr * 0.7)
            spike_ok = (peak is not None and peak - base > scan_thr) \
                and abs(late - base) < max(0.15, 2.5 * sigma)
            if sustained or spike_ok:
                cand = k
                break
        if cand is not None:
            break

    if cand is None:
        if rule_c_applies(act_t, act_y, ct, cy, thresh):
            return "insufficient_data", None
        return "no_change", None

    # ---- refine onset to the first sustained elevated reading -----
    dep = first_departure(ct, cy, base, scan_thr,
                          max(1, cand - 10), min(cn, cand + 25),
                          t_min=ct[cand] - 7.0)
    onset_idx = dep if dep is not None else cand
    onset = ct[onset_idx]

    # ---- confirmation requirements (on active readings) ------------
    pre_act = [tt for tt in act_t if tt < onset]
    post_act = [tt for tt in act_t if tt >= onset]
    if len(pre_act) < 6 or len(post_act) < 7:
        if rule_c_applies(act_t, act_y, ct, cy, thresh):
            return "insufficient_data", None
        return "no_change", None
    if pre_act[-1] - pre_act[0] < 10.0 or \
            post_act[-1] - post_act[0] < 14.0:
        if rule_c_applies(act_t, act_y, ct, cy, thresh):
            return "insufficient_data", None
        return "no_change", None

    # ---- shape classification --------------------------------------
    post = cy[onset_idx:]
    pn = len(post)
    third = max(1, pn // 3)
    post_med = median(post)
    post_early = median(post[:third])
    post_late = median(post[-third:])
    rise_gap = post_late - post_early
    # Rolling peak over the early post period (a short spike occupies
    # only a few readings; a first-third median would dilute it).
    spike_peak = None
    for j in range(0, min(pn - 5, 20)):
        w = median(post[j:j + 6])
        if spike_peak is None or w > spike_peak:
            spike_peak = w

    # A restart transient (a brief elevation right after a long gap)
    # is not a spike; a long elevation is a genuine spike even after
    # a gap.
    pre_gap = (ct[onset_idx] - ct[onset_idx - 1]) if onset_idx > 0 \
        else 0.0
    spike_thr = max(0.18, 2.5 * sigma)
    up = [ct[onset_idx + j] for j in range(pn)
          if post[j] - base > thresh]
    if spike_peak is not None and spike_peak - base > spike_thr and \
            spike_peak - post_late > 0.5 * (spike_peak - base) and \
            post_late - base < max(0.30, 3.0 * sigma) and \
            (pre_gap <= 3.0 or
             (len(up) >= 5 and up[-1] - up[0] >= 2.0)):
        # Elevated early, mostly recovered late: spike + recovery.
        # The elevation must span several readings and days.
        if len(up) >= 3 and up[-1] - up[0] >= 1.0:
            return "spike_recovery", onset
    if rise_gap > max(0.25, 3.0 * sigma) and \
            post_late - base > thresh:
        # Still rising through the end: onset is the first clear
        # departure from the baseline (bigger threshold: a gradual
        # rise only leaves the noise band some days in).
        dep2 = first_departure(ct, cy, base, rise_thr,
                               max(1, cand - 10), min(cn, cand + 30),
                               t_min=ct[cand] - 10.0)
        if dep2 is not None:
            onset = ct[dep2]
        return "sustained_rise", onset
    if post_med - base > thresh:
        return "step_stable", onset
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r",
                  encoding="utf-8") as fh:
            case = json.load(fh)
        label, onset = classify(case["timestamps"], case["values"])
        out = {"label": label,
               "onset_time": None if onset is None else round(onset, 4)}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
