"""Every verdict branch of tier1_verdicts on synthetic inputs (run before the tier-1 job: python test_tier1_verdicts.py)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tier1_verdicts as V


def eq(a, b):
    assert a == b, (a, b)


# P0
eq(V.pcdev_gate({"n1": .9, "n2": .5}, {"n1": (.8, .95), "n2": (.8, .95)}), (False, 0.5))
eq(V.pcdev_gate({G: .9 for G in "abcde"}, {G: (.8, .95) for G in "abcde"})[0], True)
eq(V.calibration_choice({"a": 0.1}, {"a": 0.2})[1], "through_training")
eq(V.calibration_choice({"a": 0.1}, {"a": 0.11})[1], "final")
assert abs(V.tan_arccos(1.0)) < 1e-12 and abs(V.tan_arccos(0.70710678) - 1.0) < 1e-6
eq(V.ou_calibrated({"n13": .95}, {"n13": .955}, .97, .975, ["n13"])["pass"], True)
eq(V.ou_calibrated({"n13": .93}, {"n13": .955}, .97, .975, ["n13"])["bad_groups"], ["n13"])
assert V.rel_ok(1.00005, 1.0) and not V.rel_ok(1.001, 1.0) and not V.rel_ok(None, 1.0)

# P1: path distance (monotone: vertical; outside range: Euclidean, signed)
path = [(1.0, 0.6), (0.9, 0.8), (0.7, 0.95)]
d, pos = V.path_distance(path, 0.95, 0.6); assert abs(d - (0.6 - 0.7)) < 1e-9 and 0 < pos < 0.5
d, _ = V.path_distance(path, 0.6, 0.85); assert d < 0 and abs(d - (-((0.1 ** 2 + 0.1 ** 2) ** 0.5))) < 1e-9
d, _ = V.path_distance([(1.0, .6), (0.8, .8), (0.9, .9), (0.7, .95)], 0.85, 0.95); assert d > 0           # non-monotone path
eq(V.p1_tolerance([[0.01, -0.08], [0.02, None]]), [0.08, 0.05])
t = [0.05] * 6
eq(V.p1_seed([0.0, 0.01, -0.02, 0.03, 0.0, 0.2], t, "vit"), "on BP's path")
eq(V.p1_seed([-0.2] * 5 + [0.0], t, "vit"), "off BP's path")
eq(V.p1_seed([0.2] * 5 + [0.0], t, "vit"), "above BP's path")
eq(V.p1_seed([0.2] * 3 + [-0.2] * 3, t, "vit"), "mixed")
eq(V.p1_seed([0.0] * 7 + [None] * 3, [0.05] * 10, "resnet"), "mixed")
eq(V.p1_combine("on BP's path", "on BP's path"), "on BP's path"); eq(V.p1_combine("on BP's path", "mixed"), "mixed")
eq(V.across_seeds(["a", "a", "a"]), "a"); eq(V.across_seeds(["a", "b", "a"]), "seed-dependent"); eq(V.across_seeds([]), "undetermined")

# P2
assert V.p2_node_tau(0.5, 0.0, [1.0, 1.0, 1.0]) == 0.5
assert V.p2_node_tau(0.5, 0.0, [0.05, 0.06, 0.04]) is None                    # gap < 0.1
assert V.p2_node_tau(0.5, 0.0, [0.2, 1.0, 1.8]) is None                       # gap < 3 SD
assert abs(V.p2_node_tau(0.8, 1.0, [0.6, 0.6, 0.6], higher_is_trained=False) - 0.5) < 1e-9   # branch CKA: lower = trained
eq(V.p2_measure([0.6, None, None, 0.7, 0.8, 0.9], "vit"), 0.75)
eq(V.p2_measure([0.6, None, None, None, 0.8, 0.9], "vit"), None)
eq(V.p2_measure([0.6], "vit", per_node=False), 0.6)
eq(V.p2_seed([0.6, 0.7, 0.9]), "middle trained"); eq(V.p2_seed([0.1, 0.2, None]), "mostly untrained")
eq(V.p2_seed([0.1, 0.7]), "partly trained"); eq(V.p2_seed([None, None]), "undetermined")
eq(V.p2_overall(["middle trained"] * 3), "middle trained"); eq(V.p2_overall(["mostly untrained"] * 3), "mostly untrained")
eq(V.p2_overall(["middle trained", "partly trained", "middle trained"]), "partly trained")
eq(V.p2_overall(["middle trained", "undetermined"]), "undetermined")

# P3
eq(V.p3_rule([0.70, 0.75, 0.72], [0.96], 0.98, 0.01), "specific")
eq(V.p3_rule([0.70, 0.75, 0.72], [0.78], 0.98, 0.01), "not specific")
eq(V.p3_rule([0.70, 0.75, 0.72], [0.85], 0.98, 0.01), "partial")
eq(V.p3_rule([0.70, 0.75, 0.72], [0.86], 0.98, 0.01), "partial")                  # far from PC but below BP's reference
eq(V.p3_rule([], [0.9], 0.98, 0.01), "undetermined")
eq(V.p3_verdict("specific", "specific", [0.19], [0.20, 0.22], "on BP's path", "middle trained"), "specific")
eq(V.p3_verdict("specific", "partial", [0.19], [0.20, 0.22], None, None), "partial")
eq(V.p3_verdict("not specific", "not specific", [0.19], [0.20, 0.22], "off BP's path", "middle trained"),
   "not specific: control reaches a different trained solution too")
eq(V.p3_verdict("not specific", "not specific", [0.19], [0.20, 0.22], "on BP's path", "partly trained"), "not specific: control lags as PC does")
eq(V.p3_verdict("specific", "specific", [0.30], [0.20, 0.22], None, None), "confounded by fit")

# P4
xs, ys, band = V.frontier([[(0.30, 0.50), (0.32, 0.52)], [(0.25, 0.45), (0.25, 0.47)], [(0.19, 0.40), (0.19, 0.40)]])
assert xs == [0.19, 0.25, 0.31] and abs(ys[1] - 0.46) < 1e-12 and band is not None
eq(V.resid(xs, ys, 0.35, 0.5), None); assert abs(V.resid(xs, ys, 0.25, 0.40) - (-0.06)) < 1e-12
eq(V.p4_rule([-0.1, -0.2], 0.05), "better"); eq(V.p4_rule([0.1, 0.2], 0.05), "worse")
eq(V.p4_rule([0.01, -0.02], 0.05), "indistinguishable"); eq(V.p4_rule([0.1, 0.0], 0.05), "mixed")
eq(V.p4_rule([0.1, None], 0.05), "undetermined"); eq(V.p4_rule([0.1], None), "undetermined")
B = {(s, m): "better" for s in (0.05, 0.1, 0.2, 0.4) for m in ("nmse_cleanalpha", "nmse_refit")}
eq(V.p4_claim(B, {"nmse_cleanalpha": "better", "nmse_refit": "better"}), "PC makes a better trade")
eq(V.p4_claim(B, {"nmse_cleanalpha": "better", "nmse_refit": "mixed"}), "mixed (no claim)")
eq(V.p4_claim(B, {"nmse_cleanalpha": "undetermined", "nmse_refit": "undetermined"}), "PC makes a better trade (secondary frontier out of range)")
eq(V.p4_claim({**B, (0.2, "nmse_cleanalpha"): "indistinguishable"}, {}), "accounted for by fitting less")
eq(V.p4_claim({**B, (0.2, "nmse_cleanalpha"): "worse"}, {}), "accounted for by fitting less")
eq(V.p4_claim({(0.2, "nmse_cleanalpha"): "better", (0.2, "nmse_refit"): "better"}, {}), "mixed (no claim)")

# P5, P6
eq(V.p5(0.30, 0.31, False)["binding"], True); eq(V.p5(0.309, 0.31, False)["binding"], False)
eq(V.p5(None, 0.31, True)["val_1e-2"], "diverged")
eq(V.p6_pair(0.80, 0.70, 0.75)["supports"], True); eq(V.p6_pair(0.77, 0.70, 0.75)["supports"], False)
eq(V.p6_pair(0.90, 0.70, None)["supports"], False)
print("test_tier1_verdicts: all branches PASS")
