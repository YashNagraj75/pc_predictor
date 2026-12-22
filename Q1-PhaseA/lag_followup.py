import json, os, sys
# Path positions of the ablation arms (extra2_prereg.md, part B; again for the rho = 100 run in part C).  Inference only.
#   python lag_followup.py <root> <outdir> <run> [<run> ...]      runs = directory names in runs_vit/stageA
ROOT, OUT, RUNS = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3:]
sys.argv = [sys.argv[0], ROOT, "states", "vit", "10", OUT]                  # tier1_analysis reads its arguments at import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, tier1_analysis as TA, tier1_verdicts as TV
A, D, L = TA.A, TA.D, TA.L; T1A = os.path.join(TA.T1, "analysis_vit"); MID0 = [j - 1 for j in TA.MID]
STEPS = [0, 25, 50, 100, 150, 200, 300, 400] + [195 * e for e in TA.TRAJ_EPOCHS]
B = "bp_d10_lr3e-3_e25_full_s"; REFS = (f"{B}3", f"{B}4")


def state(n):
    for d in (TA.ST, os.path.join(T1A, "states")):
        f = os.path.join(d, n + ".npy")
        if os.path.exists(f):
            S = np.load(f).astype(np.float32); assert np.all(np.isfinite(S)), n
            X = L.residualise(S).reshape(-1, *S.shape[2:]).astype(np.float32); return X, X - X[:, :1]
    raise FileNotFoundError(n)


def main():
    ck = json.load(open(os.path.join(T1A, "cka_d10.json"))); get = lambda a, b, k: (ck.get(f"{a}|{b}") or ck.get(f"{b}|{a}"))[k]
    ex = [{"name": r, "kind": "extra", "dir": f"{TA.SA}/{r}", "w": f"{TA.SA}/{r}/predictor.eqx", "arm": TA.cfg_of(f"{TA.SA}/{r}").arm, "seed": TA.cfg_of(f"{TA.SA}/{r}").seed}
          for r in RUNS if not os.path.exists(os.path.join(T1A, "states", r + ".npy"))]
    assert all(os.path.exists(m["w"]) for m in ex), [m["w"] for m in ex if not os.path.exists(m["w"])]
    if ex:
        vc, enc, tenc, _ = A.load_encoders(os.path.join(TA.RV, "v0_d6_s0"))
        Xte = D.load_cifar10(root=os.path.join(ROOT, "data"), n_train=-1, n_test=2000, seed=0)[2]
        TA.models = lambda kinds=None: ex; TA.mode_states(vc, enc, tenc, Xte, A.eval_masks(len(Xte), vc))
        for m in ex:
            r = json.load(open(os.path.join(TA.ST, m["name"] + ".json"))); assert r["reproduces_report"] and r["instr_vs_model_rel"] <= 1e-4, r
    refs = {n: state(n) for n in REFS}; inits = {}

    def pair(X, Y, i):                                      # CKA at the middle nodes (stream index 1.. = node 1..)
        return [L.linear_cka(X[i][:, j], Y[i][:, j]) for j in TA.MID]

    def coords(n, s):                                       # {stream|incr: (x per middle node, y per middle node)} computed from states
        X = state(n); inits.setdefault(s, state(f"init_d10_s{s}")); out = {}
        for i, k in enumerate(("stream", "incr")):
            out[k] = (pair(X, inits[s], i), np.mean([pair(X, refs[r], i) for r in REFS], 0).tolist())
        return out

    def stored(n, s, k):
        return [get(n, f"init_d10_s{s}", k)[j] for j in MID0], [float(np.mean([get(n, r, k)[j] for r in REFS])) for j in MID0]
    paths = {}
    for s in (0, 1, 2):
        names = [f"init_d10_s{s}"] + [f"{B}{s}_ep_step{t:04d}" for t in TA.TRAJ_STEPS] + [f"{B}{s}_ep_ep{e:02d}" for e in TA.TRAJ_EPOCHS]
        for k in ("stream", "incr"):
            paths[(s, k)] = [([1.0] * 6 if n.startswith("init") else [get(n, f"init_d10_s{s}", k)[j] for j in MID0], [float(np.mean([get(n, r, k)[j] for r in REFS])) for j in MID0]) for n in names]

    def place(co, seeds=(0, 1, 2)):
        r = {}
        for k in ("stream", "incr"):
            x, y = co[k]; dl, st = [], []
            for q in range(6):
                pd = [TV.path_distance([(a[q], b[q]) for a, b in paths[(s, k)]], x[q], y[q]) for s in seeds]
                pos = float(np.median([v[1] for v in pd])) * (len(STEPS) - 1); i = min(int(np.floor(pos)), len(STEPS) - 2)
                dl.append(float(np.median([v[0] for v in pd]))); st.append(STEPS[i] + (pos - i) * (STEPS[i + 1] - STEPS[i]))
            r[k] = {"x": x, "y": y, "delta": dl, "step": st, "median_step": float(np.median(st)), "verdict": TV.p1_seed(dl, [0.05] * 6, "vit")}
        r["verdict"] = TV.p1_combine(r["stream"]["verdict"], r["incr"]["verdict"]); return r
    # check: recompute gain-matched seed 0 from stored states
    g0 = "epc_alm_blk4_d10_lr3e-3_e25_full_s0_T20g12"; a, b = coords(g0, 0), {k: stored(g0, 0, k) for k in ("stream", "incr")}
    dmax = max(abs(u - v) for k in a for i in (0, 1) for u, v in zip(a[k][i], b[k][i])); print("CHECK recomputed vs stored CKA, max difference", dmax); assert dmax <= 1e-3
    out = {"check_max_diff": dmax, "models": {}}
    for r in RUNS:
        out["models"][r] = place(coords(r, 0))
    for s in (0, 1, 2):
        out["models"][f"epc_alm_blk4 seed {s} (reference)"] = place({k: stored(f"epc_alm_blk4_d10_lr3e-3_e25_full_s{s}_T20g12", s, k) for k in ("stream", "incr")})
        out["models"][f"BP final seed {s} on the other seeds' paths"] = place({k: ([get(f"{B}{s}", f"init_d10_s{s}", k)[j] for j in MID0], [float(np.mean([get(f"{B}{s}", r, k)[j] for r in REFS])) for j in MID0]) for k in ("stream", "incr")},
                                                                                    tuple(q for q in (0, 1, 2) if q != s))
    for n, r in out["models"].items():
        print("LAG", n, "median step %.0f" % r["stream"]["median_step"], "range %.0f-%.0f" % (min(r["stream"]["step"]), max(r["stream"]["step"])), "CKA to BP %.3f" % np.mean(r["stream"]["y"]), r["verdict"], flush=True)
    e3 = next((r for r in RUNS if r.startswith("epc_alm_rfix1000_")), None)
    if e3:
        m = out["models"][e3]["stream"]["median_step"]
        out["reading_rho1000"] = {"median_step": m, "reading": "a run with BP's gradient does not lag" if m >= 195 else "a run with BP's gradient lags too" if m <= 100 else "inconclusive"}
        print("READING", json.dumps(out["reading_rho1000"]))
    L.dump(out, os.path.join(OUT, "lag_" + ("rho100" if any("rfix100_" in r for r in RUNS) else "ablation") + ".json"))


if __name__ == "__main__":
    main()
