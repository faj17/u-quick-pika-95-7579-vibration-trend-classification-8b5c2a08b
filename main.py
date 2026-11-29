#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR, writes one JSON
line per .out file in MAKEFUN_OUTPUT_DIR with the same stem.

Method (all in log-amplitude space, using actual timestamps):
  1. Split inactive floor readings from active readings: the largest
     log-gap in the lower part of the sorted values, accepted when the
     lower cluster is far below the median or is interleaved in time
     with the upper cluster (a low pre-step plateau is one contiguous
     early block, floor readings are not).
  2. Flag isolated glitches (a reading far from both neighbouring
     medians while the neighbours agree).
  3. Rules A/B on the active set (glitches kept as timestamps).
  4. Spike test on rolling-median departure events (peak then
     recovery to baseline).
  5. Step vs sustained-rise by grid search over split points:
     step = two means; rise = flat baseline then a line through the
     baseline level at the split (continuity enforced). Lower total
     squared error wins; onset is the winning split time (step onset
     refined by walking back to the low-threshold crossing).
  6. Rule C: a clear upward departure confined to the last 2-5
     elevated readings with < 7 days from the departure midpoint to
     the end is insufficient_data.
Deterministic: no randomness, no time, no dict-order dependence.
Standard library only.
"""
import json
import math
import os
import sys


def median(xs):
    n = len(xs)
    if n == 0:
        return 0.0
    s = sorted(xs)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile_sorted(s, p):
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = p * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def rolling_median(xs, half=2):
    n = len(xs)
    out = [0.0] * n
    for i in range(n):
        a = i - half
        if a < 0:
            a = 0
        b = i + half + 1
        if b > n:
            b = n
        out[i] = median(xs[a:b])
    return out


def lin_slope(ts, xs):
    n = len(ts)
    if n < 2:
        return 0.0
    mt = sum(ts) / n
    mx = sum(xs) / n
    num = 0.0
    den = 0.0
    for t, x in zip(ts, xs):
        dt = t - mt
        num += dt * (x - mx)
        den += dt * dt
    if den <= 0.0:
        return 0.0
    return num / den


def active_mask(ts, values):
    """True for active readings; False for low inactive floor readings."""
    n = len(values)
    logs = [math.log(v) if v > 0 else -30.0 for v in values]
    s = sorted(logs)
    med = quantile_sorted(s, 0.5)
    cap = s[-1] - math.log(2.0)  # lower endpoint below half the max
    best_gap = 0.0
    best_i = -1
    limit = max(1, n - 5)
    for i in range(min(limit, n - 1)):
        if s[i] >= cap:
            continue
        gap = s[i + 1] - s[i]
        if gap > best_gap:
            best_gap = gap
            best_i = i
    if best_i < 0 or best_gap <= 0.4:
        return [True] * n
    thr = 0.5 * (s[best_i] + s[best_i + 1])
    low = [lv <= thr for lv in logs]
    # Strong level guard: lower cluster far below the median.
    if s[best_i] < med - math.log(4.0):
        return [not b for b in low]
    # Or interleaving: floor readings recur among active readings,
    # with the lower cluster's median far below the upper's (a
    # recurring operating level is close to the other level).
    trans = 0
    for i in range(1, n):
        if low[i] != low[i - 1]:
            trans += 1
    if trans >= 3:
        upper = [v for v, b in zip(values, low) if not b]
        lower = [v for v, b in zip(values, low) if b]
        if upper and lower and \
                math.log(median(upper)) - math.log(median(lower)) > math.log(3.0):
            return [not b for b in low]
    # Or a big gap with strong separation from the upper cluster's
    # own median (a floor block at the start of the series).
    upper = [v for v, b in zip(values, low) if not b]
    if upper and best_gap > 1.0 and \
            s[best_i] < math.log(median(upper)) - math.log(5.0):
        return [not b for b in low]
    return [True] * n


def glitch_mask(xs):
    """True for isolated glitch readings among the (active) series."""
    n = len(xs)
    bad = [False] * n
    if n < 3:
        return bad
    for i in range(n):
        left = xs[max(0, i - 4):i]
        right = xs[i + 1:i + 5]
        if left and right:
            lm = median(left)
            rm = median(right)
            if abs(lm - rm) < 0.4 and abs(xs[i] - lm) > 0.7 \
                    and abs(xs[i] - rm) > 0.7:
                bad[i] = True
        elif left:
            if abs(xs[i] - median(left)) > 1.0:
                bad[i] = True
        elif right:
            if abs(xs[i] - median(right)) > 1.0:
                bad[i] = True
    return bad


def rule_c(ta, tw, xw, rm, base0, dep_thr):
    """Rule C: tail-only departure -> insufficient_data, else None."""
    nw = len(tw)
    tail = 0
    j = nw - 1
    while j >= 0 and xw[j] > base0 + dep_thr:
        tail += 1
        j -= 1
    if tail < 2 or tail > 5:
        return None
    first_tail_t = tw[nw - tail]
    pre = [t for t in ta if t < first_tail_t]
    if not pre:
        return None
    last_pre_t = pre[-1]
    mid = 0.5 * (last_pre_t + first_tail_t)
    if ta[-1] - mid >= 7.0:
        return None
    tail_level = median(xw[nw - tail:])
    early_peak = max(rm[:nw - tail]) if nw - tail > 0 else base0
    if early_peak >= tail_level - 0.15:
        return None
    if tail >= 3:
        s = lin_slope(tw[nw - tail:], xw[nw - tail:])
        if s < -0.05:
            return None
    return "insufficient_data"


def spike_at(tw, xw, rm, k, base, dep_thr):
    """Test whether the departure at index k is a spike_recovery.
    Returns the onset time or None."""
    nw = len(tw)
    post_x = xw[k:]
    post_t = tw[k:]
    np_ = len(post_x)
    if np_ < 7:
        return None
    # Peak from a window-3 median (a short spike is buried by a
    # window-5 median when the spike holds only a few readings).
    rm3 = rolling_median(xw, 1)
    peak = max(rm3[k:])
    third = max(1, np_ // 3)
    late = median(post_x[-third:])
    peak_excess = peak - base
    late_excess = late - base
    if peak_excess <= dep_thr:
        return None
    if late_excess >= 0.45 * peak_excess:
        return None
    idx = [q for q in range(np_) if post_x[q] > base + dep_thr]
    if len(idx) < 4:
        return None
    if post_t[idx[-1]] - post_t[idx[0]] < 2.0:
        return None
    # Sustained elevation near the peak (a real spike holds near its
    # peak); a restart transient decays straight away.
    high = [q for q in range(np_)
            if post_x[q] > base + 0.7 * peak_excess]
    if len(high) >= 3:
        if post_t[high[-1]] - post_t[high[0]] < 1.5:
            return None
    elif len(high) == 2:
        if post_t[high[-1]] - post_t[high[0]] < 1.0:
            return None
    else:
        return None
    return tw[k]


def grid_search(tw, xw):
    """Best step split and best constrained-rise split.

    Returns (k_step, sse_step, gain_step, k_rise, sse_rise, gain_rise)
    with None entries when no confirmed split exists.
    """
    n = len(tw)
    px = [0.0] * (n + 1)
    px2 = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    ptx = [0.0] * (n + 1)
    for i in range(n):
        t = tw[i]
        x = xw[i]
        px[i + 1] = px[i] + x
        px2[i + 1] = px2[i] + x * x
        pt[i + 1] = pt[i] + t
        pt2[i + 1] = pt2[i] + t * t
        ptx[i + 1] = ptx[i] + t * x
    best_step = None  # (sse, k, gain)
    best_rise = None  # (sse, k, gain)
    for k in range(6, n - 6):
        if tw[k - 1] - tw[0] < 10.0:
            continue
        if tw[n - 1] - tw[k] < 14.0:
            continue
        m = n - k
        mu0 = px[k] / k
        pre_sse = px2[k] - k * mu0 * mu0
        sx = px[n] - px[k]
        sx2 = px2[n] - px2[k]
        mu1 = sx / m
        post_sse_step = sx2 - m * mu1 * mu1
        sse_step = pre_sse + post_sse_step
        if best_step is None or sse_step < best_step[0]:
            best_step = (sse_step, k, mu1 - mu0)
        # Constrained rise: x = mu0 + s*(t - tau) after tau.
        tau = tw[k]
        st = pt[n] - pt[k]
        st2 = pt2[n] - pt2[k]
        stx = ptx[n] - ptx[k]
        s1 = st - m * tau
        s2 = st2 - 2.0 * tau * st + m * tau * tau
        s3 = stx - mu0 * st - tau * (sx - m * mu0)
        if s2 <= 0.0:
            continue
        s = s3 / s2
        if s < 0.0:
            s = 0.0
        base2 = sx2 - 2.0 * mu0 * sx + m * mu0 * mu0
        post_sse_rise = base2 - 2.0 * s * s3 + s * s * s2
        sse_rise = pre_sse + post_sse_rise
        gain = s * (tw[n - 1] - tau)
        if best_rise is None or sse_rise < best_rise[0]:
            best_rise = (sse_rise, k, gain)
    return best_step, best_rise


def cpl_best(tw, xw):
    """Best continuous piecewise-linear fit: a line before the bend
    and a (steeper) line after it, meeting at the bend. The bend is
    the rise onset; unlike a flat-baseline model it is immune to
    slow pre-onset drift. Returns (sse, k, slope, gain) or None."""
    n = len(tw)
    px = [0.0] * (n + 1)
    px2 = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    ptx = [0.0] * (n + 1)
    for i in range(n):
        t = tw[i]
        x = xw[i]
        px[i + 1] = px[i] + x
        px2[i + 1] = px2[i] + x * x
        pt[i + 1] = pt[i] + t
        pt2[i + 1] = pt2[i] + t * t
        ptx[i + 1] = ptx[i] + t * x
    total_x2 = px2[n]
    best = None
    for k in range(6, n - 6):
        if tw[k - 1] - tw[0] < 10.0 or tw[n - 1] - tw[k] < 14.0:
            continue
        tau = tw[k]
        m2 = n - k
        st_pre = pt[k]
        st2_pre = pt2[k]
        stx_pre = ptx[k]
        sx_pre = px[k]
        st_post = pt[n] - pt[k]
        st2_post = pt2[n] - pt2[k]
        stx_post = ptx[n] - ptx[k]
        sx_post = px[n] - px[k]
        # Gram matrix for features [1, t (pre) / tau (post), t-tau (post)]
        g11 = float(n)
        g12 = st_pre + m2 * tau
        g13 = st_post - m2 * tau
        g22 = st2_pre + m2 * tau * tau
        g23 = tau * g13
        g33 = st2_post - 2.0 * tau * st_post + m2 * tau * tau
        h1 = sx_pre + sx_post
        h2 = stx_pre + tau * sx_post
        h3 = stx_post - tau * sx_post
        # Solve G b = h by Cramer's rule (3x3, symmetric).
        a, b, c = g11, g12, g13
        d, e, f = g12, g22, g23
        g_, h_, i_ = g13, g23, g33
        det = (a * (e * i_ - f * h_) - b * (d * i_ - f * g_)
               + c * (d * h_ - e * g_))
        if abs(det) < 1e-9:
            continue
        det1 = (h1 * (e * i_ - f * h_) - b * (h2 * i_ - f * h3)
                + c * (h2 * h_ - e * h3))
        det2 = (a * (h2 * i_ - f * h3) - h1 * (d * i_ - f * g_)
                + c * (d * h3 - h2 * g_))
        det3 = (a * (e * h3 - h2 * h_) - b * (d * h3 - h2 * g_)
                + h1 * (d * h_ - e * g_))
        b0 = det2 / det
        b1 = det3 / det
        if b1 <= 0.005 or b1 <= b0:
            continue
        sse = total_x2 - (det1 / det) * h1 - b0 * h2 - b1 * h3
        if sse < 0.0:
            sse = 0.0
        gain = b1 * (tw[n - 1] - tau)
        if best is None or sse < best[0]:
            best = (sse, k, b1, gain)
    return best


def _two_line_onset(tw, xs, lo_k, hi_k, clamp_k):
    """Two-line segmented regression on the series xs (any scale):
    a line fits the pre segment, a line fits the post segment; the
    onset is where the two lines meet (clamped near the split)."""
    n = len(tw)
    px = [0.0] * (n + 1)
    px2 = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    ptx = [0.0] * (n + 1)
    for i in range(n):
        t = tw[i]
        x = xs[i]
        px[i + 1] = px[i] + x
        px2[i + 1] = px2[i] + x * x
        pt[i + 1] = pt[i] + t
        pt2[i + 1] = pt2[i] + t * t
        ptx[i + 1] = ptx[i] + t * x

    def seg(a, b):
        m = b - a
        if m < 2:
            return None
        st = pt[b] - pt[a]
        st2 = pt2[b] - pt2[a]
        sx = px[b] - px[a]
        sx2 = px2[b] - px2[a]
        stx = ptx[b] - ptx[a]
        den = m * st2 - st * st
        if den <= 0.0:
            return None
        slope = (m * stx - st * sx) / den
        inter = (sx - slope * st) / m
        sse = sx2 - 2.0 * inter * sx - 2.0 * slope * stx \
            + m * inter * inter + 2.0 * inter * slope * st \
            + slope * slope * st2
        return (sse, inter, slope)

    best = None
    for k in range(max(6, lo_k), min(n - 6, hi_k) + 1):
        if tw[k - 1] - tw[0] < 10.0 or tw[n - 1] - tw[k] < 14.0:
            continue
        a = seg(0, k)
        b = seg(k, n)
        if a is None or b is None:
            continue
        if b[2] <= a[2]:
            continue
        tot = a[0] + b[0]
        if best is None or tot < best[0]:
            best = (tot, k, a, b)
    if best is None:
        return None
    _, k, a, b = best
    denom = b[2] - a[2]
    if denom > 1e-12:
        cross = (a[1] - b[1]) / denom
    else:
        cross = tw[k]
    lo_t = tw[max(0, k - 3)]
    hi_t = tw[min(n - 1, k + 3)]
    if cross < lo_t:
        cross = lo_t
    if cross > hi_t:
        cross = hi_t
    return cross


def refine_rise_onset(tw, xw, k_anchor):
    """Rise onset as the median of three bend estimators, each
    biased differently by the rise's shape (log-space two-line
    near the first departure, raw-space two-line globally, and
    the continuous piecewise-linear bend): the median is robust
    when one of them is pulled away by a two-stage or concave
    rise."""
    n = len(tw)
    ests = []
    cpl = cpl_best(tw, xw)
    anchor = cpl[1] if cpl is not None else k_anchor
    lg = _two_line_onset(tw, xw, anchor - 20, anchor + 20, anchor)
    if lg is not None:
        ests.append(lg)
    vw = [math.exp(x) for x in xw]
    rw = _two_line_onset(tw, vw, 6, n - 7, k_anchor)
    if rw is not None:
        ests.append(rw)
    if cpl is not None:
        ests.append(tw[cpl[1]])
    if not ests:
        return tw[k_anchor]
    return median(ests)


def classify(ts, values):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    logs = [math.log(v) if v > 0 else -30.0 for v in values]

    act = active_mask(ts, values)
    ta = [t for t, a in zip(ts, act) if a]
    xa = [x for x, a in zip(logs, act) if a]
    na = len(ta)
    if na < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    bad = glitch_mask(xa)
    tw = [t for t, b in zip(ta, bad) if not b]
    xw = [x for x, b in zip(xa, bad) if not b]
    nw = len(tw)
    if nw < 15 or tw[-1] - tw[0] < 14.0:
        return "insufficient_data", None

    diffs = [abs(xw[i + 1] - xw[i]) for i in range(nw - 1)]
    sigma = 1.4826 * median(diffs) / math.sqrt(2.0)
    if sigma < 0.02:
        sigma = 0.02
    if sigma > 0.30:
        sigma = 0.30
    dep_thr = max(0.15, 3.5 * sigma)
    on_thr = max(0.10, 2.0 * sigma)

    rm = rolling_median(xw, 2)
    base0 = median(xw[:6])

    # ---- spike test on each departure event, in order ----
    first_event = None
    i = 0
    while i < nw:
        if rm[i] <= base0 + dep_thr:
            i += 1
            continue
        k = i
        before = [j for j in range(k) if tw[j] < tw[k]]
        after = [j for j in range(k, nw)]
        conf = (len(before) >= 6 and len(after) >= 7
                and (tw[before[-1]] - tw[before[0]] >= 10.0 if before else False)
                and (tw[after[-1]] - tw[after[0]] >= 14.0 if after else False))
        if conf:
            if first_event is None:
                first_event = k
            base = median(xw[max(0, k - 20):k])
            onset = spike_at(tw, xw, rm, k, base, dep_thr)
            if onset is not None:
                return "spike_recovery", onset
        j = k
        while j < nw and rm[j] > base0 + 0.5 * dep_thr:
            j += 1
        i = max(j, k + 1)

    # ---- sustained rise from the first confirmed departure ----
    # A rise keeps climbing after the first departure (two stages
    # included); a step plateaus. The post segment must stay
    # elevated in the middle (a transient that decays first is not
    # a rise even if a later step follows).
    if first_event is not None:
        k0 = first_event
        base = median(xw[max(0, k0 - 20):k0])
        post_t = tw[k0:]
        post_x = xw[k0:]
        np_ = len(post_x)
        third = max(1, np_ // 3)
        early = median(post_x[:third])
        mid = median(post_x[third:2 * third]) if np_ >= 3 else early
        late = median(post_x[-third:])
        slope = lin_slope(post_t, post_x)
        if (mid > base + dep_thr and late - early > 0.30
                and slope > 0.005):
            return "sustained_rise", refine_rise_onset(tw, xw, k0)

    # ---- rule C before the grid: a tail-only departure (2-5
    # elevated readings at the very end) is insufficient_data, and
    # the grid must not be allowed to fit a fake rise/step to it.
    # (Only when no confirmed departure exists earlier.)
    if first_event is None:
        c = rule_c(ta, tw, xw, rm, base0, dep_thr)
        if c is not None:
            return c, None

    # ---- step vs sustained rise by grid search ----
    best_step, best_rise = grid_search(tw, xw)
    cpl = cpl_best(tw, xw)
    rise_wins = False
    if cpl is not None and cpl[3] > dep_thr:
        # A rise must still be climbing at the end; a step with a
        # finite ramp flattens out.
        kc = cpl[1]
        np_ = nw - kc
        third = max(5, np_ // 3)
        end_slope = lin_slope(tw[-third:], xw[-third:])
        if end_slope > 0.002 and (best_step is None
                                  or cpl[0] < 0.92 * best_step[0]):
            rise_wins = True
    if rise_wins:
        return "sustained_rise", refine_rise_onset(tw, xw, cpl[1])
    if best_step is not None and best_step[2] > dep_thr:
        k = best_step[1]
        base = median(xw[max(0, k - 20):k])
        j = k
        while j > 0 and rm[j - 1] > base + on_thr:
            j -= 1
        return "step_stable", tw[j]

    return "no_change", None


def solve_one(data):
    try:
        ts = data["timestamps"]
        vs = data["values"]
        if not isinstance(ts, list) or not isinstance(vs, list) \
                or len(ts) != len(vs) or len(ts) < 4:
            return "insufficient_data", None
        ts = [float(t) for t in ts]
        vs = [float(v) for v in vs]
        if any(not math.isfinite(t) for t in ts) \
                or any((not math.isfinite(v)) or v <= 0 for v in vs):
            return "insufficient_data", None
        label, onset = classify(ts, vs)
    except Exception:
        return "no_change", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = ts[0]
        onset = min(max(onset, ts[0]), ts[-1])
        onset = round(float(onset), 4)
    else:
        onset = None
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        pass
    try:
        names = sorted(os.listdir(in_dir))
    except Exception:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        label, onset = "no_change", None
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                text = fh.read()
            data = json.loads(text)
            label, onset = solve_one(data)
        except Exception:
            label, onset = "no_change", None
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"label": label, "onset_time": onset},
                                    separators=(",", ":")) + "\n")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
