# Why does the sweep's k = 4, T = 20 cell on gain-matched seed 1 (0.786) differ from the earlier screen (0.874)?  Diagnostic only.
import os, sys, json; ROOT = sys.argv[1]; sys.path.insert(0, os.path.join(ROOT, "Q1-PhaseA"))
import numpy as np, jax, jax.numpy as jnp, equinox as eqx, dial_sweep as S
A, V, D = S.A, S.V, S.D; RV = os.path.join(ROOT, "Q1-PhaseA/runs_vit"); out = {}
vc, enc, tenc, _ = A.load_encoders(os.path.join(RV, "v0_d6_s0")); X = D.load_cifar10(root=os.path.join(ROOT, "data"), n_train=-1, n_test=2000, seed=0)[0]
rng = np.random.default_rng([0, 99]); bs = []
for b in range(4):
    Xb = jnp.asarray(V.standardise(X[32 * b:32 * (b + 1)])); m = tuple(jnp.asarray(x) for x in V.sample_masks(rng, 32, vc)); ctx, Y = A.encode(enc, tenc, Xb, Xb, m[0], m[1], m[2], vc); bs.append((ctx, m, Y))
cosf = lambda a, b: float(np.asarray(a, np.float64) @ np.asarray(b, np.float64) / np.linalg.norm(np.asarray(a, np.float64)) / np.linalg.norm(np.asarray(b, np.float64)))
for s in (1, 0):
    d = f"{RV}/stageA/epc_alm_blk4_d10_lr3e-3_e25_full_s{s}_T20g12"; r = json.load(open(d + "/report.json"))
    p = eqx.tree_deserialise_leaves(d + "/predictor.eqx", A.make_predictor(vc, A.ACfg(**{k: v for k, v in r["cfg"].items() if k in A.ACfg.__dataclass_fields__})))
    old = lambda c, m, Y: float(A.credit(p, c, *m, Y, jnp.float32(1.0), 1.0, 20, 32, 12, 4.0, "epc", 8)[0])      # the earlier screen's route
    def new(c, m, Y): return cosf(S.pc_grad(p, c, m, Y, jnp.float32(1.0), 20, S.K(jnp.float32(4.0)))[0], S.bp_grad(p, c, m, Y))
    for name, f in (("old", old), ("new", new)):
        v = [[f(c, m, Y) for c, m, Y in bs]]; v.append([f(c, m, Y) for c, m, Y in bs])                                # twice: is it deterministic?
        for q in range(6):                                                                                            # relative 1e-7 nudge of the context features
            nz = np.random.default_rng(q); v.append([f(c * (1 + 1e-7 * jnp.asarray(nz.choice([-1.0, 1.0], c.shape), jnp.float32)), m, Y) for c, m, Y in bs])
        v = np.array(v); out[f"s{s}_{name}"] = v.tolist()
        print(f"seed {s} {name}: exact {v[0].round(3)} repeat equal {np.array_equal(v[0], v[1])} mean {v[0].mean():.3f}; nudged means {v[2:].mean(1).round(3)}; per batch min {v.min(0).round(3)} max {v.max(0).round(3)}", flush=True)
json.dump(out, open(sys.argv[2], "w"))
