import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp, equinox as eqx
jax.config.update("jax_default_matmul_precision", "highest")
import data as D, vit_ijepa as V, vit_epc as P, train_pred_vit as A

# Precision ablation, inference-only screen (design review B2/B3/S5, 2026-12-16; run before any ablation training).
#   python rho_screen.py <root> <out.json>
# On fixed credit batches (4 x 32 training images, the training logs' batch size), the cosine of each rule's weight update
# with BP's (global and median per-leaf, as in the logs), at checkpoints along BP's path and at PC's finals:
#   init (untrained, seed 0); BP trajectory ep02 / ep05 / ep25 of the tier-1 rerun s0 (if present); BP final s0;
#   E7 (epc_alm_blk4) finals s0-s2; E4 (epc_alm_k4) final s0.
# Rules: E1 (ePC + multipliers, rho 1), E2 (ePC, rho 1), ePC + multipliers at fixed rho in {1e2, 3e2, 1e3, 1e4, 1e5},
#   E7 (per-prediction rho = max(1, gain/4)), S1 (state PC, rho 1, no multipliers) and S2 (state PC + multipliers, per-prediction
#   gain/4) each at T in {20, 80, 320}.  Also the smallest per-leaf gradient RMS of E1 / E2 (Adam eps 1e-8 check, review S5).
# Pre-registered uses (written before the screen runs):
#   E3's rho = the first of 1e3, 3e2, 1e2 whose median-leaf cosine is >= 0.99 at init AND at the BP final, and < 0.95 at the
#   E7 and E4 finals (mean over E7 seeds); if none qualifies, 1e3 is used and the choice is flagged "no discriminating rho".
#   E2 is trained only if its median-leaf cosine at init is >= 0.3.
#   S2 / S1 vs T: if S2's cosine at the E7 finals rises by > 0.1 from T 20 to T 320, S2's training result is read as "state
#   relaxation at the matched T = 20 budget" (latency), not as a test of the parameterisation's conditioning (section 4).
EPS_ADAM = 1e-8
RHOS = (1e2, 3e2, 1e3, 1e4, 1e5)
QUICK = os.environ.get("SCREEN_QUICK") == "1"     # CPU logic test only: 1 batch, T in (20, 40); never used for the real screen
TS = (20, 40) if QUICK else (20, 80, 320)


def main(root, out, depth=10):
    RV = os.path.join(root, "Q1-PhaseA/runs_vit"); SA = os.path.join(RV, "stageA"); T1 = os.path.join(RV, "tier1")
    vc, enc, tenc, _ = A.load_encoders(os.path.join(RV, "v0_d6_s0"))
    Xtr = D.load_cifar10(root=os.path.join(root, "data"), n_train=-1, n_test=2000, seed=0)[0]
    ck = {}
    a0 = A.ACfg(arm="bp", depth=depth); ck["init_s0"] = (a0, A.make_predictor(vc, a0))
    load = lambda d, w=None: (lambda a: (a, eqx.tree_deserialise_leaves(w or d + "/predictor.eqx", A.make_predictor(vc, a))))(
        A.ACfg(**{k: v for k, v in json.load(open(d + "/report.json"))["cfg"].items() if k in A.ACfg.__dataclass_fields__}))
    rr = f"{T1}/bp_d{depth}_lr3e-3_e25_full_s0_ep"
    for e in (2, 5, 25):
        f = f"{rr}/epochs/ep{e:02d}.eqx"
        if os.path.exists(f): ck[f"bp_traj_ep{e:02d}"] = load(rr, f)
    ck["bp_final_s0"] = load(f"{SA}/bp_d{depth}_lr3e-3_e25_full_s0")
    for s in (0, 1, 2): ck[f"e7_final_s{s}"] = load(f"{SA}/epc_alm_blk4_d{depth}_lr3e-3_e25_full_s{s}_T20g12")
    e4 = sorted(glob.glob(f"{SA}/epc_alm_k4_d{depth}_lr*_e25_full_s0_T20g12"))
    if e4: ck["e4_final_s0"] = load(e4[0])
    rng = np.random.default_rng([0, 99]); batches = []
    for b in range(1 if QUICK else 4):
        Xb = jnp.asarray(V.standardise(Xtr[32 * b:32 * (b + 1)])); m = tuple(jnp.asarray(x) for x in V.sample_masks(rng, 32, vc))
        ctx, Y = A.encode(enc, tenc, Xb, Xb, m[0], m[1], m[2], vc); batches.append((ctx, m, Y))
    rules = {"E1": ("epc", 1.0, 1.0, 20, 0.0), "E2": ("epc", 1.0, 0.0, 20, 0.0), "E7": ("epc", 1.0, 1.0, 20, 4.0)}
    rules.update({f"rho{int(r)}": ("epc", r, 1.0, 20, 0.0) for r in RHOS})
    for T in TS:
        rules[f"S1_T{T}"] = ("spc", 1.0, 0.0, T, 0.0); rules[f"S2_T{T}"] = ("spc", 1.0, 1.0, T, 4.0)
    res = {}
    for cn, (a, p) in ck.items():
        res[cn] = {}
        for rn, (meth, rho, alpha, T, rrel) in rules.items():
            g, ml = [], []
            for ctx, m, Y in batches:
                c1, _, _, cl, _ = A.credit(p, ctx, *m, Y, jnp.float32(rho), alpha, T, 32, 12, rrel, meth, 8)
                g.append(float(c1)); ml.append(float(np.median(np.asarray(cl))))
            res[cn][rn] = {"cos": float(np.mean(g)), "median_leaf_cos": float(np.mean(ml))}
            print("SCREEN", cn, rn, round(res[cn][rn]["cos"], 4), round(res[cn][rn]["median_leaf_cos"], 4), flush=True)
        for rn in ("E1", "E2"):                  # smallest per-leaf gradient RMS (Adam eps check)
            meth, rho, alpha, T, rrel = rules[rn]; ctx, m, Y = batches[0]
            gr = P.grads(p, ctx, *m, Y, meth, rho=jnp.float32(rho), alpha=alpha, T=T, chunk=32, gn_iters=12, rho_rel=rrel)[0]
            rms = [float(jnp.sqrt(jnp.mean(x ** 2))) for x in jax.tree_util.tree_leaves(eqx.filter(gr, eqx.is_inexact_array)) if x.size > 1]
            res[cn][rn]["min_leaf_rms"] = min(rms); res[cn][rn]["near_eps"] = bool(min(rms) < 10 * EPS_ADAM)
    q = lambda c, r: res[c][r]["median_leaf_cos"]
    pcf = [c for c in res if c.startswith("e7_final")]; e4 = [c for c in res if c.startswith("e4_final")]
    choice = None
    for r in (1e3, 3e2, 1e2):
        rn = f"rho{int(r)}"
        if q("init_s0", rn) >= 0.99 and q("bp_final_s0", rn) >= 0.99 and np.mean([q(c, rn) for c in pcf]) < 0.95 and all(q(c, rn) < 0.95 for c in e4):
            choice = r; break
    s2rise = float(np.mean([q(c, f"S2_T{TS[-1]}") - q(c, "S2_T20") for c in pcf]))
    dec = {"E3_rho": choice or 1e3, "E3_flag": None if choice else "no discriminating rho", "E2_train": q("init_s0", "E2") >= 0.3,
           "S2_rise_T20_to_T320": s2rise, "S2_reading": "latency at the matched T=20 budget" if s2rise > 0.1 else "conditioning test",
           "adam_eps_flags": {c: [rn for rn in ("E1", "E2") if res[c][rn]["near_eps"]] for c in res}}
    json.dump({"screen": res, "decisions": dec, "quick_test_mode": QUICK}, open(out, "w"), indent=1); print("DECISIONS", json.dumps(dec), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
