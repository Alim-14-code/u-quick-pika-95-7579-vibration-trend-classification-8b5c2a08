#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads a UTF-8 JSON line from each .in file in MAKEFUN_INPUT_DIR
(default /input) with keys "timestamps" and "values" (equal-length
arrays of irregularly sampled positive vibration amplitudes over
elapsed days), and writes one UTF-8 JSON line per case to the matching
.out file in MAKEFUN_OUTPUT_DIR (default /output) with keys "label"
and "onset_time".

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Standard library only.

Method, in log space:
  * separate low inactive (floor) readings from active readings:
    candidate splits are the large gaps between sorted log values
    plus the Otsu split (which must also sit on a real gap); a split
    counts as floor only when the lower cluster is at most 0.35x the
    upper median and the lower readings interleave in time with the
    upper ones, overlap them, or span the series while the upper
    cluster only appears at the very end (a step's old level fails
    all three time tests);
  * rules A (<15 active readings) and B (active span <14 days) give
    insufficient_data and take precedence over any shape;
  * a smoothed binned curve is compared with the opening baseline;
    a departure is significant when it exceeds both 0.14 log units
    and 3.5x the bin-to-bin scatter (capped at 0.30);
  * the coarse change point is the first bin clearly above baseline
    whose following bins stay up (a lone high bin is a transient,
    not a change); onset is the first sustained elevation near it,
    where "sustained" is judged against 0.8x the significance
    threshold and the point-to-point noise, so a cycle bounce or a
    slow pre-rise excursion cannot trigger it early;
  * spike (peak then recovery of at least 60% of the peak
    departure, with a genuine multi-day elevated run followed by
    readings settled near the end level; a brief elevation right
    after a long inactive gap is a restart transient, not a spike),
    sustained rise (still climbing after onset) and step (new flat
    plateau) are told apart from the end level, the peak level and
    the end slope, with levels re-estimated around the found onset;
    the rise/step call uses a significance test on the end slope,
    so a flat step with noisy bins is not called a rise and a
    slowing rise is not called a step;
  * a gradual rise crosses the high trigger bar days after the true
    onset, so for a rise the onset is pulled back: either by
    back-extrapolating the fitted log slope when the rise is a
    clean slow exponential (early/late slopes agree), or by walking
    back to the last reading still at baseline, where "baseline"
    is judged from the bins well before the trigger, with a
    plateau just before the trigger (an excursion or operating
    level) allowed to count as baseline;
  * a departure confined to the last 2-5 elevated readings inside
    7 days is rule C, also insufficient_data; a tail that is still
    clearly elevated at the last reading but too short to confirm
    is insufficient_data as well.
"""

import json
import math
import os
from bisect import bisect_left


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _pct(sorted_xs, q):
    if not sorted_xs:
        return 0.0
    i = q * (len(sorted_xs) - 1)
    lo = int(i)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (i - lo)


def _log(v):
    if v <= 0.0 or not math.isfinite(v):
        return math.log(1e-9)
    return math.log(v)


def _slope(pts):
    """Least-squares slope of log value on time."""
    n = len(pts)
    if n < 2:
        return 0.0
    mt = sum(p[0] for p in pts) / n
    mv = sum(p[1] for p in pts) / n
    den = sum((p[0] - mt) ** 2 for p in pts)
    if den <= 0:
        return 0.0
    return sum((p[0] - mt) * (p[1] - mv) for p in pts) / den


def _slope_se(pts, slope):
    """Standard error of the least-squares slope."""
    n = len(pts)
    if n < 3:
        return 0.0
    mt = sum(p[0] for p in pts) / n
    mv = sum(p[1] for p in pts) / n
    ss = sum((p[0] - mt) ** 2 for p in pts)
    if ss <= 0:
        return 0.0
    resid = sum((p[1] - (mv + slope * (p[0] - mt))) ** 2 for p in pts)
    var = resid / max(1, n - 2)
    return math.sqrt(var / ss)


def split_floor(times, logs):
    """Return a boolean list, True where the reading is active."""
    n = len(logs)
    order = sorted(range(n), key=lambda i: logs[i])
    sl = [logs[i] for i in order]
    span = times[-1] - times[0]
    cands = []
    for k in range(n - 1):
        gap = sl[k + 1] - sl[k]
        if gap >= 0.35 and k + 1 >= 3 and n - (k + 1) >= 3:
            if k + 1 >= 0.05 * n:
                cands.append((gap, k))
    cands.sort(reverse=True)
    # Otsu split on the log values; it must sit on a real gap too.
    tot = sum(sl)
    s1 = 0.0
    best_var = -1.0
    best_k = None
    for k in range(n - 1):
        s1 += sl[k]
        n1 = k + 1
        n2 = n - n1
        if n1 < 3 or n2 < 3:
            continue
        m1 = s1 / n1
        m2 = (tot - s1) / n2
        var = n1 * n2 / float(n * n) * (m1 - m2) ** 2
        if var > best_var:
            best_var = var
            best_k = k
    if best_k is not None and sl[best_k + 1] - sl[best_k] >= 0.35:
        cands.append((0.0, best_k))
    rejected = []
    for _gap, k in cands:
        lo_n = k + 1
        lo_med = median(sl[:lo_n])
        if any(abs(lo_med - r) < 0.5 for r in rejected):
            continue
        hi_med = median(sl[lo_n:])
        if hi_med - lo_med < math.log(1.0 / 0.35):
            rejected.append(lo_med)
            continue
        lo_times = sorted(times[order[i]] for i in range(lo_n))
        hi_times = sorted(times[order[i]] for i in range(lo_n, n))
        # Time evidence: interleaving, percentile overlap, or a
        # lower cluster spanning the series with the upper cluster
        # only at the very end.
        close = 0
        for x in lo_times:
            p = bisect_left(hi_times, x)
            best = None
            for j in (p - 1, p):
                if 0 <= j < len(hi_times):
                    d = abs(x - hi_times[j])
                    if best is None or d < best:
                        best = d
            if best is not None and best <= 3.0:
                close += 1
        inter = close / len(lo_times) if lo_times else 0.0
        over = 0.0
        if span > 0:
            lo = max(_pct(lo_times, 0.05), _pct(hi_times, 0.05))
            hi = min(_pct(lo_times, 0.95), _pct(hi_times, 0.95))
            over = max(0.0, hi - lo) / span
        lo_span = (_pct(lo_times, 0.95) - _pct(lo_times, 0.05)) / span \
            if span > 0 else 0.0
        hi_span = (_pct(hi_times, 0.95) - _pct(hi_times, 0.05)) / span \
            if span > 0 else 0.0
        floor_like = (
            inter >= 0.3
            or over >= 0.15
            or (lo_span >= 0.4 and hi_span < 0.15)
        )
        if floor_like:
            active = [True] * n
            for i in range(lo_n):
                active[order[i]] = False
            return active
        rejected.append(lo_med)
    return [True] * n


def flag_glitches(logs):
    """Flag isolated readings far from their neighbours.

    A glitch is a single reading whose log value differs from the
    median of its (up to) six neighbours by more than 0.7.
    """
    n = len(logs)
    flags = [False] * n
    for i in range(n):
        neigh = []
        for j in range(max(0, i - 3), min(n, i + 4)):
            if j != i:
                neigh.append(logs[j])
        if len(neigh) < 3:
            continue
        if abs(logs[i] - median(neigh)) > 0.7:
            flags[i] = True
    return flags


def make_bins(times, logs, target=40):
    """Time bins with median log value and median time each."""
    n = len(times)
    if n == 0:
        return [], []
    t0 = times[0]
    span = times[-1] - t0
    nb = max(6, min(target, n // 2 if n // 2 >= 6 else 6))
    width = span / nb if span > 0 else 1.0
    buckets = {}
    for t, y in zip(times, logs):
        idx = int((t - t0) / width) if width > 0 else 0
        if idx >= nb:
            idx = nb - 1
        buckets.setdefault(idx, []).append((t, y))
    bt = []
    bv = []
    for idx in sorted(buckets):
        pts = buckets[idx]
        bt.append(median([p[0] for p in pts]))
        bv.append(median([p[1] for p in pts]))
    return bt, bv


def classify(times, values):
    n = len(times)
    if n < 4:
        return {"label": "insufficient_data", "onset_time": None}
    logs = [_log(v) for v in values]
    active = split_floor(times, logs)
    at = [t for t, a in zip(times, active) if a]
    ay = [y for y, a in zip(logs, active) if a]
    # Rule A: fewer than 15 active readings.
    if len(at) < 15:
        return {"label": "insufficient_data", "onset_time": None}
    # Rule B: active span under 14 days.
    if at[-1] - at[0] < 14.0:
        return {"label": "insufficient_data", "onset_time": None}

    glitch = flag_glitches(ay)
    ct = [t for t, g in zip(at, glitch) if not g]
    cy = [y for y, g in zip(ay, glitch) if not g]
    if len(ct) < 8:
        ct, cy = at, ay
    span = ct[-1] - ct[0]

    bt, bv = make_bins(ct, cy)
    if len(bt) < 4:
        bt, bv = ct, cy
    # Significance threshold from the bin-to-bin scatter, with a
    # 0.14 log-unit floor so negligible drift never counts.
    if len(bv) >= 3:
        diffs = [abs(bv[j] - bv[j - 1]) for j in range(1, len(bv))]
        sig_bin = 1.4826 * median(diffs) / math.sqrt(2.0)
    else:
        sig_bin = 0.05
    thresh = max(0.14, min(3.5 * sig_bin, 0.30))
    # Point-to-point noise (cycle bounce included) for the onset
    # trigger, so a single noisy excursion cannot fire it early.
    if len(cy) >= 3:
        pdiffs = [abs(cy[i] - cy[i - 1]) for i in range(1, len(cy))]
        sig_pt = 1.4826 * median(pdiffs)
    else:
        sig_pt = 0.1
    trig = max(0.8 * thresh, sig_pt)

    win = max(10.0, 0.25 * span)
    pre_vals = [y for t, y in zip(ct, cy) if t <= ct[0] + win]
    if len(pre_vals) < 3:
        pre_vals = cy[:5]
    end_vals = [y for t, y in zip(ct, cy) if t >= ct[-1] - win]
    if len(end_vals) < 3:
        end_vals = cy[-5:]
    l0 = median(pre_vals)
    l1 = median(end_vals)
    peak = max(bv)
    peak_dep = peak - l0
    end_dep = l1 - l0

    def confirmed(onset):
        pre = [t for t in at if t < onset]
        post = [t for t in at if t >= onset]
        if len(pre) < 6 or len(post) < 7:
            return False
        if pre[-1] - pre[0] < 10.0:
            return False
        if post[-1] - post[0] < 14.0:
            return False
        return True

    def tail_rule_c():
        """Rule C: a clear upward departure only at the very end,
        with 2 to 5 elevated active readings, and under 7 days from
        the midpoint between the last pre-departure active reading
        and the first elevated tail reading to the last active
        reading (full active timestamps, before glitch removal)."""
        k = 0
        for i in range(len(cy) - 1, -1, -1):
            if cy[i] > l0 + thresh:
                k += 1
            else:
                break
        if k < 2 or k > 5:
            return False
        first_tail = len(cy) - k
        if first_tail == 0:
            return False
        first_t = ct[first_tail]
        pre = [t for t in at if t < first_t]
        if not pre:
            return False
        mid = 0.5 * (pre[-1] + first_t)
        if at[-1] - mid >= 7.0:
            return False
        if cy[-1] <= l0 + thresh:
            return False
        tail_med = median(cy[first_tail:])
        # A return to an earlier high regime does not trigger C.
        pre_bins = [v for t, v in zip(bt, bv) if t < first_t]
        if pre_bins and max(pre_bins) >= tail_med - 0.1:
            return False
        # A decaying tail is a restart transient, not C.
        if cy[-1] < cy[first_tail] - 0.5 * thresh:
            return False
        return True

    def refined_onset(c_coarse):
        """First sustained elevation near the coarse change point:
        one reading clearly above baseline (against the
        significance threshold and the point-to-point noise) with
        the next three readings' median also above it.  Falls back
        to c_coarse."""
        lo_t = c_coarse - 4.0
        hi_t = c_coarse + 2.0
        for i in range(len(cy) - 3):
            if ct[i] < lo_t or ct[i] > hi_t:
                continue
            if cy[i] <= l0 + trig:
                continue
            nxt = median(cy[i + 1:i + 4])
            if nxt > l0 + trig:
                prev = ct[i - 1] if i > 0 else ct[0]
                return 0.5 * (prev + ct[i])
        return c_coarse

    def spike_valid(onset, base, pk, end_level):
        """The elevation is a genuine multi-reading, multi-day run
        that ends in readings settled near the end level.  A brief
        elevation right after a long inactive gap is a restart
        transient, not a spike."""
        mid = base + 0.5 * (pk - base)
        start = None
        for i, t in enumerate(ct):
            if t >= onset:
                start = i
                break
        if start is None:
            return False
        # The run ends at the first two consecutive readings at or
        # below mid, but only once the run has actually gone above
        # mid: low readings before the spike starts (a noise bump
        # or the baseline reading just before it) must not end a
        # run that has not begun.
        run_end = len(ct) - 1
        low_run = 0
        seen_high = False
        for i in range(start, len(ct)):
            if cy[i] > mid:
                seen_high = True
                low_run = 0
            elif seen_high:
                low_run += 1
                if low_run >= 2:
                    run_end = i - 2
                    break
        elev = [(t, y) for t, y in zip(ct, cy)
                if t >= onset and t <= ct[run_end]
                and y > base + thresh]
        if len(elev) < 4:
            return False
        elev_span = elev[-1][0] - elev[0][0]
        if elev_span < 2.0:
            return False
        prev_t = ct[start - 1] if start > 0 else ct[0]
        if elev_span <= 2.5 and onset - prev_t >= 7.0:
            return False
        rec = [(t, y) for t, y in zip(ct, cy)
               if t > ct[run_end] and abs(y - end_level) <= thresh]
        if len(rec) < 3:
            return False
        if rec[-1][0] - rec[0][0] < 2.0:
            return False
        return True

    has_departure = peak_dep > thresh or end_dep > thresh
    if not has_departure:
        if tail_rule_c():
            return {"label": "insufficient_data", "onset_time": None}
        return {"label": "no_change", "onset_time": None}

    # Coarse change location: first bin clearly above baseline
    # whose following bins (next 10% of the span) stay up.  A lone
    # high bin is a transient or a glitch, not a change.
    c_coarse = None
    fwd = 0.10 * span
    for j in range(len(bt)):
        if bv[j] > l0 + 0.8 * thresh:
            nxt = [v for t, v in zip(bt, bv)
                   if bt[j] < t <= bt[j] + fwd]
            if nxt and median(nxt) > l0 + 0.8 * thresh:
                c_coarse = bt[j]
                break
    if c_coarse is None:
        c_coarse = bt[max(range(len(bt)), key=lambda j: bv[j])]
    onset = refined_onset(c_coarse)

    # Levels re-estimated around the found onset.
    pre2 = [y for t, y in zip(ct, cy) if t < onset]
    l0b = median(pre2) if len(pre2) >= 3 else l0
    end20 = [y for t, y in zip(ct, cy) if t >= ct[-1] - 0.2 * span]
    l1_end = median(end20) if len(end20) >= 3 else l1
    post7 = [y for t, y in zip(ct, cy) if t >= onset + 7.0]
    l1_post = median(post7) if len(post7) >= 3 else l1_end
    peak_dep2 = peak - l0b
    end_dep2 = l1_end - l0b
    end_dep_post = l1_post - l0b
    rec_frac = (peak - l1_end) / peak_dep2 if peak_dep2 > 0 else 0.0

    def refine_rise_onset(onset0):
        """A gradual rise crosses the high trigger bar days after
        the true onset.  Pull it back, but only with evidence that
        survives the pre-onset excursions: (1) for a clean slow
        exponential rise, back-extrapolate the fitted log slope
        from a robust point on the rise, gated on the early and
        late slopes agreeing; (2) otherwise walk back to the last
        reading still at baseline.  The walk-back bar is judged
        from the bins well before the trigger (the global
        threshold is inflated by the rise itself), and a flat
        plateau in the last 10 days before the trigger -- an
        excursion or an operating level -- counts as baseline, so
        the walk-back stops at its end instead of running through
        it to the series start."""
        post = [(t, y) for t, y in zip(ct, cy) if t >= onset0]
        if len(post) >= 8:
            early = [(t, y) for t, y in post if t <= onset0 + 15.0]
            late = [(t, y) for t, y in post if t > onset0 + 15.0]
            if len(early) >= 3 and len(late) >= 3:
                g_all = _slope(post)
                g_e = _slope(early)
                g_l = _slope(late)
                if (g_all < 0.025 and g_e > 0 and g_l > 0
                        and 0.5 <= g_l / g_e <= 2.0):
                    ref = [(t, y) for t, y in zip(ct, cy)
                           if onset0 - 3.0 <= t <= onset0 + 7.0]
                    if len(ref) >= 3:
                        t_ref = median([t for t, _ in ref])
                        y_ref = median([y for _, y in ref])
                        o2 = t_ref - (y_ref - l0b) / g_all
                        if onset0 - 8.0 <= o2 <= onset0 and confirmed(o2):
                            return o2
        # Walk-back bar from the bins well before the trigger.
        far = [(t, v) for t, v in zip(bt, bv) if t < onset0 - 10.0]
        if len(far) >= 3:
            fd = [abs(far[j][1] - far[j - 1][1])
                  for j in range(1, len(far))]
            sig_far = 1.4826 * median(fd) / math.sqrt(2.0) if fd else 0.0
            thresh_far = max(0.14, min(3.5 * sig_far, 0.30))
        else:
            thresh_far = thresh
        eps = 0.6 * thresh_far
        near = [(t, v) for t, v in zip(bt, bv)
                if onset0 - 10.0 <= t < onset0]
        if len(near) >= 3:
            near_slope = _slope(near)
            if abs(near_slope) < 0.01:
                # Flat plateau just before the trigger: it is an
                # excursion or an operating level, so the walk-back
                # must stop at its end, not run through it.
                top = max(v - l0b for _t, v in near)
                eps = max(eps, top + 0.02)
        j = None
        for i in range(len(ct)):
            if ct[i] < onset0 and cy[i] <= l0b + eps:
                j = i
        if j is not None and j + 1 < len(ct):
            o1 = 0.5 * (ct[j] + ct[j + 1])
            if onset0 - 10.0 <= o1 <= onset0 and confirmed(o1):
                return o1
        return onset0

    # Spike first: peak well above baseline, recovery of at least
    # 60% of the peak departure, end well below the peak.
    if (peak_dep2 > thresh and rec_frac >= 0.6
            and end_dep2 <= 0.45 * peak_dep2):
        if spike_valid(onset, l0b, peak, l1_end) and confirmed(onset):
            return {"label": "spike_recovery",
                    "onset_time": round(onset, 4)}

    # Step or sustained rise: the level stays high after onset.
    if end_dep_post > thresh:
        # End slope measured only on post-onset bins in the last
        # quarter of the span, so the change itself cannot fake a
        # rising end.  A rise needs an end-slope gain that is both
        # material (>0.10 log units over the window) and
        # significant against the residual scatter, so a flat step
        # with noisy bins is not called a rise.
        lo_slope = max(onset + 3.0, ct[-1] - 0.25 * span)
        s_bt = [t for t in bt if t >= lo_slope]
        s_bv = [v for t, v in zip(bt, bv) if t >= lo_slope]
        slope = 0.0
        slen = 0.0
        se = 0.0
        if len(s_bt) >= 3:
            pts = list(zip(s_bt, s_bv))
            slope = _slope(pts)
            se = _slope_se(pts, slope)
            slen = s_bt[-1] - s_bt[0]
        rise_gain = slope * slen
        label = ("sustained_rise"
                 if rise_gain > max(0.10, 2.0 * se * slen)
                 else "step_stable")
        if label == "sustained_rise":
            refined = refine_rise_onset(onset)
            if confirmed(refined):
                onset = refined
        if confirmed(onset):
            return {"label": label, "onset_time": round(onset, 4)}
        return {"label": "insufficient_data", "onset_time": None}

    # A departure that peaks but neither holds at the end nor
    # recovers cleanly (e.g. a lone transient) is not a change.
    if tail_rule_c():
        return {"label": "insufficient_data", "onset_time": None}
    # A tail that is still clearly elevated at the last reading is
    # an unconfirmed change, not a no-change.
    run = []
    for y in reversed(cy):
        if y > l0 + thresh:
            run.append(y)
        else:
            break
    if len(run) >= 2 and median(run) > l0 + 1.5 * thresh:
        return {"label": "insufficient_data", "onset_time": None}
    return {"label": "no_change", "onset_time": None}


def run_case(data):
    times = data["timestamps"]
    values = data["values"]
    result = classify(times, values)
    if result["onset_time"] is not None:
        result["onset_time"] = min(max(result["onset_time"],
                                       times[0]), times[-1])
    return result


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), encoding="utf-8") as f:
            data = json.load(f)
        result = run_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
