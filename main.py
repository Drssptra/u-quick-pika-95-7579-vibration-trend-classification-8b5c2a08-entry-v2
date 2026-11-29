"""Vibration trend classification and onset estimation (v2).

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR and writes one JSON line {"label": ..., "onset_time": ...}
per matching .out file. Python 3.13 standard library only; deterministic.

Method (log-amplitude domain):
  1. Split low "floor" (inactive) readings from active ones with a
     gap analysis on sorted log values, guarded so a genuine time-separated
     step is never mistaken for a floor.
  2. Remove isolated glitches (high spikes and low drop-outs) against
     local time-window medians.
  3. Frequency domain: a Lomb-Scargle-style periodogram over trial
     periods 0.7-7 days finds daily/weekly operating cycles; a
     significant cyclic component is fitted and removed so cycles
     cannot masquerade as a trend change.
  4. A 3-point running median (which cannot smear across a step),
     then a change-point scan: for every candidate onset, compare
     the median of the raw values in the 14 days before with the
     median in the 14 days after.
  5. Classify from pre / post / peak / end levels plus a Theil-Sen
     slope of the late post-onset segment (sustained rise keeps
     climbing, a step plateaus, a spike recovers). Onset is refined
     by a four-model kink fit (step / anchored-line rise / 7- or
     14-day ramp / spike plateau) around the scan's change point,
     plus a sharp-jump snap for two-stage steps.
  6. Apply the insufficient_data rules (A/B/C) and the confirmation
     requirements (6 readings / 10 days before, 7 readings / 14 days
     after onset) exactly as the competition states them.
"""
import json
import math
import os
from bisect import bisect_left, bisect_right
from statistics import median


def _med(a):
    return median(a)


def _q(a, f):
    s = sorted(a)
    return s[min(len(s) - 1, max(0, int(f * (len(s) - 1))))]


def _logs(vs):
    pos = sorted(v for v in vs if v > 0)
    scale = pos[len(pos) // 2] if pos else 1.0
    floor = 1e-3 * scale
    return [math.log10(v if v > floor else floor) for v in vs]


# ---------------------------------------------------------------- floor split
def _floor_split(ts, lg):
    """Return a boolean active mask, or all-True when no floor is found.

    Two detectors, in order:
    (a) tight bottom run: the lowest readings form a tight cluster
        (within 0.3 dex) separated from the rest by a density valley
        (the next 0.3 dex holds far fewer readings per dex) and by
        level (>= 0.45 dex between medians). This catches interleaved
        floor readings, where no single log gap exists.
    (b) largest log gap, as a fallback.
    Both are guarded so a genuine time-separated step (two clusters,
    each spanning >= 14 days, with no time overlap) is never split.
    """
    n = len(ts)
    order = sorted(range(n), key=lambda i: lg[i])
    sl = [lg[i] for i in order]

    def _guarded(lo_idx, hi_idx, thr):
        if len(lo_idx) < 2 or len(hi_idx) < 2 or len(lo_idx) > 0.7 * n:
            return None
        tlo = [ts[i] for i in lo_idx]
        thi = [ts[i] for i in hi_idx]
        disjoint = max(tlo) < min(thi) or max(thi) < min(tlo)
        if disjoint and (max(tlo) - min(tlo)) >= 14 and (max(thi) - min(thi)) >= 14:
            return None
        return [10.0 ** x > thr for x in lg]

    # (a) tight bottom run
    k = 0
    while k + 1 < n and sl[k + 1] - sl[0] <= 0.30:
        k += 1
    if k >= 2:
        run = sl[:k + 1]
        rest = sl[k + 1:]
        nxt = [x for x in rest if x <= sl[k] + 0.30]
        dens_run = len(run) / max(0.05, run[-1] - run[0] + 0.05)
        dens_nxt = len(nxt) / 0.30
        if (len(rest) >= 2 and _med(rest) - _med(run) >= 0.45
                and dens_run > 3.0 * max(dens_nxt, 1.0)):
            thr = 10.0 ** ((sl[k] + sl[k + 1]) / 2.0)
            got = _guarded(order[:k + 1], order[k + 1:], thr)
            if got is not None:
                return got
    # (b) largest log gap
    gaps = sorted(((sl[k + 1] - sl[k], k) for k in range(n - 1)), reverse=True)
    for gap, k in gaps:
        if gap < 0.40:
            break
        lo, hi = sl[:k + 1], sl[k + 1:]
        if _q(lo, 0.9) - _q(lo, 0.1) > 0.6:
            continue
        if _med(hi) - _med(lo) < 0.5:
            continue
        thr = 10.0 ** ((sl[k] + sl[k + 1]) / 2.0)
        got = _guarded(order[:k + 1], order[k + 1:], thr)
        if got is not None:
            return got
    return [True] * n


# ------------------------------------------------------------------- glitches
def _clean(t, y):
    """Drop isolated glitches and low drop-outs. A reading is a glitch
    only if it deviates from BOTH its preceding and its following
    neighbours, so a genuine step edge (deviating on one side only)
    is never removed. Returns kept indices."""
    m = len(t)
    keep = [True] * m
    for i in range(m):
        pa = bisect_left(t, t[i] - 7.0)
        pb = bisect_right(t, t[i] + 7.0)
        pv = [y[j] for j in range(pa, i)]
        nx = [y[j] for j in range(i + 1, pb)]
        if len(pv) >= 3 and len(nx) >= 3:
            pm, nm = _med(pv), _med(nx)
            if y[i] - pm > 0.5 and y[i] - nm > 0.5:
                keep[i] = False  # isolated high glitch
            elif pm - y[i] > 0.5 and nm - y[i] > 0.5:
                keep[i] = False  # isolated low drop-out
    # A glitch pair survives the time-window test only if both
    # members sit inside each other's windows; the second pass
    # below (both-sides local medians) catches stragglers.
    # Second pass: points far below the local level on both sides
    # (missed floor readings), iterated.
    for _ in range(2):
        idx = [i for i in range(m) if keep[i]]
        if len(idx) < 6:
            break
        changed = False
        for pos, i in enumerate(idx):
            pv = [y[j] for j in idx[max(0, pos - 4):pos]]
            nx = [y[j] for j in idx[pos + 1:pos + 5]]
            if len(pv) >= 2 and len(nx) >= 2:
                if y[i] < min(_med(pv), _med(nx)) - 0.35:
                    keep[i] = False
                    changed = True
        if not changed:
            break
    return [i for i in range(m) if keep[i]]


# ------------------------------------------------------- frequency (cycles)
def _remove_cycle(t, y):
    """Lomb-Scargle-ish scan for a dominant daily/weekly operating
    cycle; remove it if strong. Conservative on purpose: a step or
    spike can masquerade as a long-period sinusoid on short, uneven
    series, so only short periods (<= 7 days) with strong power and
    a modest amplitude are ever removed.

    Returns (detrended y, dominant period or None)."""
    n = len(t)
    if n < 40:
        return y, None
    mean = sum(y) / n
    yc = [v - mean for v in y]
    var = sum(v * v for v in yc) / n
    if var <= 0:
        return y, None
    span = t[-1] - t[0]
    periods = []
    p = 0.7
    while p <= 7.0:
        periods.append(p)
        p *= 1.12
    best = (0.0, None, None, None)
    for per in periods:
        if span < 3.0 * per:
            continue
        w = 2.0 * math.pi / per
        ss = sc = s = c = 0.0
        for ti, yi in zip(t, yc):
            sn, cs = math.sin(w * ti), math.cos(w * ti)
            ss += sn * sn
            sc += sn * cs
            s += yi * sn
            c += yi * cs
        den = ss * n - sc * sc
        if den == 0:
            continue
        a = (s * n - c * sc) / den
        b = (c * ss - s * sc) / den
        power = (a * s + b * c) / n / var if var > 0 else 0.0
        if power > best[0]:
            best = (power, per, a, b)
    power, per, a, b = best
    if per is None or power < 0.40:
        return y, None
    amp = math.hypot(a, b)
    if amp > 0.35:
        return y, None
    w = 2.0 * math.pi / per
    out = [yi - (a * math.sin(w * ti) + b * math.cos(w * ti))
           for ti, yi in zip(t, y)]
    return out, per


# ------------------------------------------------------------------ smoothing
def _medk(y, k):
    """k-point running median (index-based, not time-based).

    A time-window median smears a step whenever the post-change
    sampling density dwarfs the pre-change density (a dense tail
    drags the last pre-change medians up to the post level). A
    centred odd window can hold at most (k-1)/2 readings from the
    other side of a step, so its median always stays on the correct
    side. The 3-point version tracks fast changes for noise
    estimation; the 7-point version suppresses recurring operating
    levels for onset fitting.
    """
    h = k // 2
    n = len(y)
    out = []
    for i in range(n):
        out.append(_med(y[max(0, i - h):min(n, i + h + 1)]))
    return out


def _theil_sen(t, y):
    """Robust slope: median of pairwise slopes over a thinned sample."""
    n = len(t)
    if n < 4:
        return 0.0
    step = max(1, n // 60)
    idx = list(range(0, n, step))
    slopes = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            dt = t[idx[b]] - t[idx[a]]
            if dt >= 1.0:
                slopes.append((y[idx[b]] - y[idx[a]]) / dt)
    return _med(slopes) if slopes else 0.0


def _win_level(t, s, t0, t1, min_n=3):
    a = bisect_left(t, t0)
    b = bisect_right(t, t1)
    if b - a < min_n:
        return None
    return _med(s[a:b])


def _kink_onset(t, s, tau_j, thr):
    """Refine the onset by a local multi-model fit around the scan's
    change point tau_j (search [tau_j-21, tau_j+14] only, so a flat
    stretch far from any change cannot win on noise). Four models
    compete per tau:
      A (step):  flat pre before tau, flat post after tau.
      B (rise):  flat pre before tau, then a line anchored at the
                 pre level with the median post slope.
      C (ramp):  flat pre before tau, a 7- or 14-day linear ramp up to
                 the plateau level (median of [tau+7, tau+21]),
                 then flat at the plateau. A short ramp cannot
                 absorb an abrupt step that starts days later.
      D (spike): flat pre, an elevated plateau for dur days
                 (dur in 7/14/21/28), then flat at the pre level
                 again. Without D, the recovery after a spike
                 punishes the true onset under models A-C.
    The tau minimising the mean absolute residual over
    [tau-21, tau+28] is the onset; on ties the earliest wins.
    Returns (cost, tau, pre_level, post_level) or None."""
    n = len(t)
    best = None
    for j in range(n):
        tau = t[j]
        if tau < t[tau_j] - 21.0 or tau > t[tau_j] + 14.0:
            continue
        pre = _before(t, s, j, 3)
        post = _after(t, s, j, 3)
        if pre is None:
            pre = _contig_med(t, s, j, 28.0, 7.0, 2, False)
        if post is None:
            post = _contig_med(t, s, j, 28.0, 7.0, 2, True)
        post14 = _range_med(t, s, tau + 7.0, tau + 21.0, 3)
        post21 = _range_med(t, s, tau + 14.0, tau + 28.0, 3)
        if post21 is None:
            post21 = post14
        if pre is None or post is None:
            continue
        # Only upward changes count: a tau whose post level is not
        # above its pre level is a downward drift or a flat edge,
        # not the onset of an upward change.
        if post - pre < 0.5 * thr:
            continue
        a = bisect_left(t, tau)
        b = bisect_right(t, tau + 28.0)
        if b - a < 4:
            continue
        slopes = []
        for k in range(a, b):
            dt = t[k] - tau
            if dt >= 0.5:
                slopes.append((s[k] - pre) / dt)
        slope = _med(slopes) if slopes else 0.0
        if slope < 0.0:
            slope = 0.0
        peaks = []
        for dur in (7.0, 14.0, 21.0, 28.0):
            pk = _range_med(t, s, tau, tau + dur, 3, 0.75)
            if pk is not None:
                peaks.append((dur, pk))
        ca = bisect_left(t, tau - 21.0)
        cb = bisect_right(t, tau + 28.0)
        if cb - ca < 6:
            continue
        err_a = err_b = err_c7 = err_c14 = 0.0
        err_d = [0.0] * len(peaks)
        cnt = 0
        for k in range(ca, cb):
            tk = t[k]
            if tk < tau:
                pa = pb = pc7 = pc14 = pre
                pd = [pre] * len(peaks)
            else:
                pa = post
                pb = pre + slope * (tk - tau)
                # Two SEPARATE ramp models: a 7-day ramp to the
                # [tau+7, tau+21] plateau, and a 14-day ramp to the
                # [tau+14, tau+28] plateau. (A single model that
                # ramps 7 days then restarts is discontinuous and
                # spuriously fits two-stage steps.)
                if post14 is None:
                    pc7 = post
                elif tk < tau + 7.0:
                    pc7 = pre + (post14 - pre) * (tk - tau) / 7.0
                else:
                    pc7 = post14
                if post21 is None:
                    pc14 = post
                elif tk < tau + 14.0:
                    pc14 = pre + (post21 - pre) * (tk - tau) / 14.0
                else:
                    pc14 = post21
                pd = [pk if tk < tau + dur else pre for dur, pk in peaks]
            err_a += abs(s[k] - pa)
            err_b += abs(s[k] - pb)
            err_c7 += abs(s[k] - pc7)
            err_c14 += abs(s[k] - pc14)
            for q in range(len(peaks)):
                err_d[q] += abs(s[k] - pd[q])
            cnt += 1
        cost = min([err_a, err_b, err_c7, err_c14] + err_d) / cnt
        if best is None or cost < best[0] - 1e-12:
            best = (cost, tau, pre, post)
    if best is None:
        return None
    return best[0], best[1], best[2], best[3]


def _before(t, y, j, min_n=4, short=14.0, long=28.0, min_span=6.0):
    """Median of the readings before index j. Starts with a 14-day
    window and extends (to 28 days) only when starved, so a gap or
    a floor cluster cannot starve the window the way a fixed time
    window can. Extension stops at a >7-day gap unless the level is
    continuous across it. The used readings must span >= 6 days
    (or number >= 8), so the first few readings of a series never
    form a "level"."""
    a = bisect_left(t, t[j] - short)
    # Extend one reading at a time. A >7-day gap is crossed only
    # when the level is continuous across it (new reading within
    # 0.25 dex of the window median): a gap before a genuine step
    # (case 10) must be crossed to reach the baseline, but a gap
    # that hides a change (case 13) must not swallow the far side.
    while len(y[a:j]) < min_n and a > 0 and t[j] - t[a - 1] <= long:
        if t[a] - t[a - 1] > 7.0 and a < j \
                and abs(y[a - 1] - _med(y[a:j])) > 0.25:
            break
        a -= 1
    vals = y[a:j]
    if len(vals) < min_n:
        return None
    if len(vals) < 8 and t[j - 1] - t[a] < min_span:
        return None
    return _med(vals)


def _after(t, y, j, min_n=4, short=14.0, long=28.0, min_span=6.0):
    """Median of the readings from index j, mirroring _before."""
    b = bisect_right(t, t[j] + short)
    while len(y[j:b]) < min_n and b < len(t) and t[b] - t[j] <= long:
        if t[b] - t[b - 1] > 7.0 and b > j \
                and abs(y[b] - _med(y[j:b])) > 0.25:
            break
        b += 1
    vals = y[j:b]
    if len(vals) < min_n:
        return None
    if len(vals) < 8 and t[b - 1] - t[j] < min_span:
        return None
    return _med(vals)



def _contig_med(t, y, j, horizon=28.0, max_gap=7.0, min_n=2, fwd=True):
    """Median of the readings starting at index j and running
    forward (fwd) or backward, stopping at the first gap larger
    than max_gap or beyond the horizon. Returns None when fewer
    than min_n readings are contiguous."""
    n = len(t)
    if fwd:
        b = j
        while b + 1 < n and t[b + 1] - t[j] <= horizon \
                and t[b + 1] - t[b] <= max_gap:
            b += 1
        vals = y[j:b + 1]
    else:
        a = j
        while a - 1 >= 0 and t[j] - t[a - 1] <= horizon \
                and t[a] - t[a - 1] <= max_gap:
            a -= 1
        vals = y[a:j + 1]
    return _med(vals) if len(vals) >= min_n else None


def _range_med(t, y, t0, t1, min_n=3, q=0.5):
    """Quantile `q` of the readings in [t0, t1] (median by default;
    q=0.75 for a spike peak, whose first readings may still be
    baseline)."""
    a = bisect_left(t, t0)
    b = bisect_right(t, t1)
    vals = y[a:b]
    if len(vals) < min_n:
        return None
    return _q(vals, q)


def _edge_level(t, y, t0, t1, fallback):
    """Median of y in [t0, t1]; falls back to fewer readings, then to
    a single fallback value, so sparse edges never yield None."""
    a = bisect_left(t, t0)
    b = bisect_right(t, t1)
    if b - a >= 2:
        return _med(y[a:b])
    if b - a == 1:
        return y[a]
    return fallback


# ---------------------------------------------------------------------- solve
def solve(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    lg = _logs(vs)
    active = _floor_split(ts, lg)
    ai = [i for i in range(n) if active[i]]
    if len(ai) < 15 or ts[ai[-1]] - ts[ai[0]] < 14:
        return "insufficient_data", None
    t = [ts[i] for i in ai]
    y = [lg[i] for i in ai]
    m = len(t)

    keep = _clean(t, y)
    if len(keep) >= 15:
        t = [t[i] for i in keep]
        y = [y[i] for i in keep]
    m = len(t)
    if m < 15 or t[-1] - t[0] < 14:
        return "insufficient_data", None

    # Thin very dense series so index windows keep meaning days.
    if m > 1200:
        st = m / 1200.0
        pick = [int(i * st) for i in range(1200)]
        t = [t[i] for i in pick]
        y = [y[i] for i in pick]
        m = len(t)

    # Frequency domain: remove a dominant operating cycle.
    yd, period = _remove_cycle(t, y)
    # Light smoothing that cannot smear across a step.
    sm = _medk(yd, 3)

    # Noise scale from residuals against the smoothed series.
    res = [yd[i] - sm[i] for i in range(m)]
    mr = _med(res)
    mad = _med([abs(r - mr) for r in res])
    sig = max(0.01, min(0.30, 1.4826 * mad))
    thr = max(0.06, 3.0 * sig)

    span = t[-1] - t[0]
    w0 = max(10.0, 0.20 * span)
    base = _edge_level(t, yd, t[0], t[0] + w0, yd[0])
    end = _edge_level(t, yd, t[-1] - w0, t[-1], yd[-1])
    drift = end - base

    # ---- change-point scan: medians of the readings either side of
    # each candidate, on the RAW (cycle-removed) values, so no
    # smoothing can leak post-change readings into the pre window.
    # Time-based (14-day windows, extending to 28 days only when
    # starved, and only across level-continuous gaps): a gap or a
    # floor cluster must not starve either side.
    def _scan_levels(j):
        pre = _before(t, yd, j, 4)
        post = _after(t, yd, j, 4)
        # A starved post window at the very end (a short elevated
        # tail, rule C) may still hold a clear change. Fall back to
        # the remaining readings, but only for a CLEAR departure
        # (>= 2x threshold), so a 2-reading noise tail never seeds
        # a split.
        if post is None:
            # Only the readings contiguous with j (no >7-day gap),
            # never the whole rest of the series: a far-away
            # plateau across a gap must not seed a phantom split
            # (dev-6, case 13).
            cand = _contig_med(t, yd, j, 28.0, 7.0, 2, True)
            if cand is not None and pre is not None and cand - pre >= 2.0 * thr:
                post = cand
        return pre, post

    best_d = 0.0
    best_j = None
    best_pre = best_post = None
    for j in range(m):
        pre, post = _scan_levels(j)
        if pre is None or post is None:
            continue
        d = post - pre
        if d > best_d:
            best_d, best_j, best_pre, best_post = d, j, pre, post

    # Earliest candidate achieving nearly the best split (onset bracketing).
    tau_j = best_j
    if best_j is not None:
        for j in range(m):
            pre, post = _scan_levels(j)
            if pre is None or post is None:
                continue
            if post - pre >= 0.85 * best_d:
                tau_j = j
                best_pre, best_post = pre, post
                break

    slope_all = _theil_sen(t, sm)
    rise_sig = slope_all * span > thr and drift > thr

    if best_d < thr and abs(drift) < thr and not rise_sig:
        return "no_change", None

    # ---- classify from levels around the change; onset via kink fit
    kink = _kink_onset(t, sm, tau_j, thr) if tau_j is not None else None
    if kink is None:
        return "no_change", None
    kink_cost, tau, pre_lvl, post_lvl = kink
    # Model-comparison guard: a genuine change fits a two-piece
    # model far better than a flat line over the same window.
    # Correlated-noise wandering and scattered recurring levels
    # do not, so they are rejected here instead of being forced
    # into a change label.
    fa = bisect_left(t, tau - 21.0)
    fb = bisect_right(t, tau + 28.0)
    if fb - fa >= 6:
        fmed = _med(sm[fa:fb])
        flat_cost = sum(abs(v - fmed) for v in sm[fa:fb]) / (fb - fa)
        if flat_cost > 0 and kink_cost >= 0.70 * flat_cost:
            return "no_change", None
    # Snap to the sharpest local jump within +-10 days: a step may
    # be preceded by a small gradual drift, but the oracle's onset
    # is the sharp edge (e.g. a two-stage step whose main jump
    # follows a slow rise, and whose kink lands ~8 days early
    # because a 14-day ramp model smooths over drift+jump).
    # Only a jump that dominates the whole level change counts;
    # gradual rises and ramps have no such jump and keep the kink.
    # Size the snap by the overall change (scan best split / end
    # drift), not by the kink's own post-pre, which a gradual
    # pre-rise can dilute below the threshold.
    change = max(best_d, end - pre_lvl)
    jump_thr = max(0.45 * change, 4.0 * sig)
    if change <= thr:
        jump_thr = float("inf")  # no real level change: never snap
    best_jump = None
    for i in range(1, m):
        if tau - 10.0 <= t[i] <= tau + 10.0 and t[i] - t[i - 1] <= 2.0:
            jump = sm[i] - sm[i - 1]
            if best_jump is None or jump > best_jump[0]:
                best_jump = (jump, t[i])
    if best_jump is not None and best_jump[0] > jump_thr:
        tau = best_jump[1]
        pre_lvl = _win_level(t, sm, tau - 21.0, tau - 1e-9, 3) or pre_lvl
        post_lvl = _win_level(t, sm, tau, tau + 14.0, 3) or post_lvl
    peak_w = sm[bisect_left(t, tau):bisect_right(t, tau + 35.0)]
    peak = _q(peak_w, 0.85) if peak_w else end
    post_idx = [i for i in range(m) if t[i] >= tau]
    post_span = (t[-1] - tau) if post_idx else 0.0
    # Mid-post level: the middle third of the post period. (An
    # earlier version used [tau+14, tau+35], which overlaps the
    # end window when the onset is late and hides real rises.)
    mid_lvl = _win_level(t, sm, tau + post_span / 3.0, tau + 2.0 * post_span / 3.0, 3)
    if mid_lvl is None:
        mid_lvl = end
    # Late slope: only the tail of the post period, over a long
    # window. A step (even with a finite ramp) is flat there; a
    # sustained rise keeps climbing. A short late window can be
    # fooled by an aliased daily cycle, so it is never the sole test.
    late0 = max(tau + 14.0, t[-1] - 0.5 * max(post_span, 1.0))
    late_idx = [i for i in range(m) if t[i] >= late0]
    slope_late = _theil_sen([t[i] for i in late_idx], [sm[i] for i in late_idx]) \
        if len(late_idx) >= 8 else 0.0
    late_len = (t[-1] - late0) if late_idx else 0.0

    recovered = (peak - end) > 0.5 * (peak - pre_lvl)
    rise_amt = end - pre_lvl
    still_rising = (((end - mid_lvl) > max(0.08, 0.35 * max(0.0, mid_lvl - pre_lvl))
                     and slope_late > 0.0)
                    or (late_len >= 21.0
                        and slope_late * late_len > max(0.10, 0.30 * rise_amt)))

    if recovered and (peak - pre_lvl) > thr:
        label = "spike_recovery"
    elif still_rising and drift > thr:
        label = "sustained_rise"
    else:
        label = "step_stable"
    tau = min(max(tau, ts[0]), ts[-1])

    # ---- confirmation rules (counted on cleaned active readings)
    pre_n = [i for i in range(m) if t[i] < tau]
    post_n = [i for i in range(m) if t[i] >= tau]
    ok_pre = len(pre_n) >= 6 and len(pre_n) > 1 and t[pre_n[-1]] - t[pre_n[0]] >= 10
    ok_post = len(post_n) >= 7 and len(post_n) > 1 and t[post_n[-1]] - t[post_n[0]] >= 14
    if not (ok_pre and ok_post):
        # Rule C: clear upward departure only at the very end, 2-5
        # elevated readings, departure shorter than 7 days.
        if len(post_n) <= 5 and len(post_n) >= 2:
            return "insufficient_data", None
        # Decaying tail = restart transient, not a change.
        if len(post_n) >= 2:
            h = max(1, len(post_n) // 2)
            first = _med([sm[i] for i in post_n[:h]])
            last = _med([sm[i] for i in post_n[h:]])
            if last < first - 0.05:
                return "no_change", None
        # Unconfirmed but sustained elevation: not enough evidence.
        if len(post_n) >= 6 or (post_n and t[post_n[-1]] - t[post_n[0]] >= 7):
            return "insufficient_data", None
        return "no_change", None

    return label, tau


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(ind, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = solve(data["timestamps"], data["values"])
        out = {"label": label,
               "onset_time": (round(onset, 4) if onset is not None else None)}
        out_path = os.path.join(outd, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
