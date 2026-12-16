"""Pre-registered decision rules of the tier-1 readings P0-P6 (wiki: Method - Tier-1 controls; design review rev 2, section 4).
Pure functions on numbers, no JAX: unit-tested branch by branch in test_tier1_verdicts.py before the job starts.  Every
threshold is a named constant here and nowhere else."""
import math
import numpy as np

# ---------------------------------------------------------------- constants (pre-registered)
P0_REPRO_REL = 1e-4          # reruns / analysis code reproduce the reports
P0_PCDEV_FRAC = 0.8          # pcdev gate: fraction of groups whose final-weight 32-image cosine lies in the late-third range
P0_OU_GROUP_TOL = 0.01       # bp_ou calibration: each middle group's Adam-metric cosine within this of PC's target
P0_OU_TOTAL_TOL = 0.02       # ... and the total (reported; see wiki for why the total is looser than the per-group gate)
CALIB_SWITCH = 0.25          # pcdev: calibrate to the through-training deviation if it differs from the final one by more
P1_TOL_MIN = 0.05            # P1 tolerance floor
P1_NEED = {"vit": 5, "resnet": 8}          # nodes out of 6 / 10 for a per-seed P1 verdict
P2_NEED_VALID = {"vit": 4, "resnet": 7}    # valid nodes needed for a per-node P2 measure
P2_GAP_MIN, P2_GAP_SD = 0.1, 3.0           # anchor gap >= max(0.1, 3 x SD over BP seeds)
P2_TRAINED, P2_UNTRAINED = 0.5, 0.25
P3_SPECIFIC_GAP, P3_NOT_SPECIFIC_GAP = 0.10, 0.05
P3_REF_MIN, P3_REF_SD = 0.05, 2.0
P4_BAND_SD = 2.0
P5_MARGIN = 0.002
P6_MARGIN = 0.03


def rel_ok(a, b, tol=P0_REPRO_REL):
    return a is not None and b is not None and abs(a - b) <= tol * abs(b)


# ---------------------------------------------------------------- P0(c) pcdev gate and calibration choice
def pcdev_gate(final32, late_rng):
    """final32: {G: cosine at final weights, 32-image batches}; late_rng: {G: (min, max)} of the logged late-third values.
    Returns (pass, fraction inside)."""
    gs = [G for G in final32 if G in late_rng]
    if not gs:
        return False, 0.0
    inside = [late_rng[G][0] <= final32[G] <= late_rng[G][1] for G in gs]
    fr = float(np.mean(inside)); return fr >= P0_PCDEV_FRAC, fr


def tan_arccos(c):
    c = float(np.clip(c, 0.05, 1.0)); return math.tan(math.acos(c))


def calibration_choice(s_final, s_train):
    """s_final / s_train: {G: orthogonal ratio} at the final weights / through training (converted).  Returns the profile
    to use and which one: the through-training one if the median relative difference over groups exceeds CALIB_SWITCH."""
    gs = [G for G in s_final if G in s_train and s_final[G] > 0]
    d = float(np.median([abs(s_train[G] / s_final[G] - 1.0) for G in gs])) if gs else 0.0
    return (dict(s_train), "through_training", d) if d > CALIB_SWITCH else (dict(s_final), "final", d)


# ---------------------------------------------------------------- P0(d) bp_ou calibration
def ou_calibrated(realised_groups, target_groups, realised_total, target_total, mid_groups):
    """realised_*: median logged Adam-metric cosine after the preconditioning start; targets from pcdev."""
    bad = [G for G in mid_groups if G not in realised_groups or abs(realised_groups[G] - target_groups[G]) > P0_OU_GROUP_TOL]
    tot_ok = realised_total is not None and target_total is not None and abs(realised_total - target_total) <= P0_OU_TOTAL_TOL
    return {"pass": not bad, "bad_groups": bad, "total_within": bool(tot_ok)}


# ---------------------------------------------------------------- P1 trajectory plane
def path_distance(path, x0, y0):
    """path: [(x, y)] in training order (init first).  Signed distance of (x0, y0) from the path: the vertical offset at x0
    where the path is monotone in x and x0 lies within its range, otherwise the minimum Euclidean distance to its segments,
    signed by the vertical offset at the closest point.  Also returns the fractional position along the path (0 = init)."""
    xs = np.array([p[0] for p in path], float); ys = np.array([p[1] for p in path], float)
    mono = bool(np.all(np.diff(xs) <= 0) or np.all(np.diff(xs) >= 0))
    best, bs, bpos = math.inf, 0.0, 0.0
    for i in range(len(xs) - 1):
        ax, ay, bx, by = xs[i], ys[i], xs[i + 1], ys[i + 1]; dx, dy = bx - ax, by - ay; L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else float(np.clip(((x0 - ax) * dx + (y0 - ay) * dy) / L2, 0.0, 1.0))
        cx, cy = ax + t * dx, ay + t * dy; d = math.hypot(x0 - cx, y0 - cy)
        if d < best:
            best, bs, bpos = d, (1.0 if y0 >= cy else -1.0), (i + t) / (len(xs) - 1)
    if mono and min(xs) <= x0 <= max(xs):
        o = np.argsort(xs); return float(y0 - np.interp(x0, xs[o], ys[o])), bpos
    return bs * best, bpos


def p1_seed(deltas, tol, arch):
    """deltas / tol: per middle node.  'on' / 'off' (below) / 'above' / 'mixed'."""
    need = P1_NEED[arch]; ok = [d is not None for d in deltas]
    on = sum(1 for d, t, k in zip(deltas, tol, ok) if k and abs(d) <= t)
    off = sum(1 for d, t, k in zip(deltas, tol, ok) if k and d < -t)
    ab = sum(1 for d, t, k in zip(deltas, tol, ok) if k and d > t)
    return "on BP's path" if on >= need else "off BP's path" if off >= need else "above BP's path" if ab >= need else "mixed"


def p1_combine(stream_v, incr_v):
    return stream_v if stream_v == incr_v else "mixed"


def across_seeds(vs):
    vs = list(vs)
    if not vs:
        return "undetermined"
    return vs[0] if all(v == vs[0] for v in vs) else "seed-dependent"


def p1_tolerance(ladder_deltas_per_node):
    """ladder_deltas_per_node: per node, the deltas of the ladder models.  t_j = max(0.05, max |delta|)."""
    return [max([P1_TOL_MIN] + [abs(d) for d in ds if d is not None]) for ds in ladder_deltas_per_node]


# ---------------------------------------------------------------- P2 are the middle layers trained?
def p2_node_tau(v_model, v_spc, v_bp_seeds, higher_is_trained=True):
    """One node of one measure: tau = (model - sPC) / (BP mean - sPC) for a measure that grows with training (reset ratio),
    or with the signs flipped (branch CKA to own init).  None if the anchor gap is too small."""
    m = float(np.mean(v_bp_seeds)); sd = float(np.std(v_bp_seeds, ddof=1)) if len(v_bp_seeds) > 1 else 0.0
    gap = (m - v_spc) if higher_is_trained else (v_spc - m)
    if gap < max(P2_GAP_MIN, P2_GAP_SD * sd):
        return None
    return ((v_model - v_spc) if higher_is_trained else (v_spc - v_model)) / gap


def p2_measure(taus, arch, per_node=True):
    """Median tau over the valid nodes, or None if fewer than the required number are valid."""
    v = [t for t in taus if t is not None]
    if per_node and len(v) < P2_NEED_VALID[arch]:
        return None
    if not v:
        return None
    return float(np.median(v))


def p2_seed(measures):
    """measures: the determined median taus of one seed (None = undetermined, ignored)."""
    v = [m for m in measures if m is not None]
    if not v:
        return "undetermined"
    if all(m >= P2_TRAINED for m in v):
        return "middle trained"
    if all(m <= P2_UNTRAINED for m in v):
        return "mostly untrained"
    return "partly trained"


def p2_overall(seed_verdicts):
    vs = list(seed_verdicts)
    if not vs or any(v == "undetermined" for v in vs):
        return "undetermined"
    if all(v == "middle trained" for v in vs):
        return "middle trained"
    if all(v == "mostly untrained" for v in vs):
        return "mostly untrained"
    return "partly trained"


# ---------------------------------------------------------------- P3 specificity
def p3_rule(c_pc, c_ctrl, bp_ref, bp_sd):
    """c_pc / c_ctrl: per-seed statistic (mean middle-node CKA to BP).  'specific' / 'not specific' / 'partial'."""
    if not c_pc or not c_ctrl:
        return "undetermined"
    if max(c_pc) <= min(c_ctrl) - P3_SPECIFIC_GAP and min(c_ctrl) >= bp_ref - max(P3_REF_MIN, P3_REF_SD * bp_sd):
        return "specific"
    if min(c_ctrl) <= max(c_pc) + P3_NOT_SPECIFIC_GAP:
        return "not specific"
    return "partial"


def p3_verdict(primary, secondary, ctrl_clean, pc_clean, ctrl_p1, ctrl_p2):
    """primary / secondary: p3_rule on different-seed / same-seed statistics."""
    if ctrl_clean and pc_clean and max(ctrl_clean) > max(pc_clean) + (max(pc_clean) - min(pc_clean)):
        return "confounded by fit"
    v = primary if primary == secondary else "partial"
    if v == "not specific":
        trained_off = ctrl_p1 == "off BP's path" and ctrl_p2 == "middle trained"
        return "not specific: control reaches a different trained solution too" if trained_off else "not specific: control lags as PC does"
    return v


# ---------------------------------------------------------------- P4 noise at matched clean error
def frontier(groups):
    """groups: list of lists of (clean, noise) points, one list per ladder length / the BP finals.  Returns (xs, ys, band):
    piecewise-linear through the per-group means sorted by clean error; band = P4_BAND_SD x pooled within-group SD."""
    pts = sorted((float(np.mean([p[0] for p in g])), float(np.mean([p[1] for p in g]))) for g in groups if g)
    ss, dof = 0.0, 0
    for g in groups:
        if len(g) > 1:
            y = np.array([p[1] for p in g]); ss += float(np.sum((y - y.mean()) ** 2)); dof += len(g) - 1
    band = P4_BAND_SD * math.sqrt(ss / dof) if dof else None
    return [p[0] for p in pts], [p[1] for p in pts], band


def resid(xs, ys, clean, noise):
    if not xs or not (min(xs) <= clean <= max(xs)):
        return None
    return float(noise - np.interp(clean, xs, ys))


def p4_rule(rs, band):
    """rs: residual per seed (None = outside the frontier's range)."""
    if not rs or band is None or any(r is None for r in rs):
        return "undetermined"
    if all(r < -band for r in rs):
        return "better"
    if all(r > band for r in rs):
        return "worse"
    if all(abs(r) <= band for r in rs):
        return "indistinguishable"
    return "mixed"


def p4_claim(v, v_secondary_02):
    """v: {(sigma, metric): verdict} on the primary frontier; v_secondary_02: {metric: verdict} at sigma 0.2, low-lr frontier."""
    b02 = all(v.get((0.2, m)) == "better" for m in ("nmse_cleanalpha", "nmse_refit"))
    other = any(all(v.get((s, m)) == "better" for m in ("nmse_cleanalpha", "nmse_refit")) for s in (0.1, 0.4))
    sv = [v_secondary_02.get(m) for m in ("nmse_cleanalpha", "nmse_refit")]
    sec = all(x in ("better", "undetermined") for x in sv)   # out of the low-lr frontier's range = no evidence either way
    if b02 and other and sec:
        return "PC makes a better trade" + ("" if all(x == "better" for x in sv) else " (secondary frontier out of range)")
    if v.get((0.2, "nmse_cleanalpha")) in ("indistinguishable", "worse"):
        return "accounted for by fitting less"
    return "mixed (no claim)"


# ---------------------------------------------------------------- P5 and P6
def p5(val_1e2, val_3e3, diverged=False):
    if diverged:
        return {"val_1e-2": "diverged", "val_3e-3": val_3e3, "binding": False}
    return {"val_1e-2": val_1e2, "val_3e-3": val_3e3, "binding": bool(val_1e2 < val_3e3 - P5_MARGIN)}


def p6_pair(a, n1, n2):
    """a: PC pair agreement; n1: init-init null; n2: BP cross-seed agreement at the pair's distance from init (None = n/a)."""
    null = max(n1, n2) if n2 is not None else None
    return {"agreement": a, "null": null, "supports": bool(null is not None and a >= null + P6_MARGIN)}
