import os, sys
ROOT = sys.argv[1] if len(sys.argv) > 1 else ""   # project root (for the encoder-backed aggregation test)
sys.argv = sys.argv[:1] + ["", ""]                # gradloc reads ROOT/OUT at import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_default_matmul_precision", "highest")
import vit_ijepa as V, train_pred_vit as A, latent_vit as LV, gradloc as GL
# Known-answer tests for gradloc.py and the ResNet branch of latent_vit.forward_instr; exit 1 on any failure.
OK = [True]


def check(name, ok, info=""):
    """Record and print one test result."""
    OK[0] &= bool(ok); print(f"  [{'PASS' if ok else 'FAIL'}] {name} {info}", flush=True)


vc = V.VCfg(); rng = np.random.default_rng(3); B = 4
ci, cv, ti, tv = V.sample_masks(rng, B, vc)
ctx = jnp.asarray(rng.standard_normal((B, vc.ntok, vc.dim)), jnp.float32)
for arch, depth in (("resnet", 3), ("vit", 2)):
    pred = A.make_predictor(vc, A.ACfg(arch=arch, depth=depth))
    # exact per-context-token ||J_c||_F^2 from the dense Jacobian, against the probe estimate (many and production probes)
    ex, est16, estN = [], [], []
    for b in range(B):
        for k in range(ti.shape[1]):
            a = (jnp.asarray(ci[b]), jnp.asarray(cv[b]), jnp.asarray(ti[b, k]), jnp.asarray(tv[b, k]))
            f = lambda z: (pred(z, *a) * a[3][:, None]).ravel()
            J = np.asarray(jax.jacrev(f)(ctx[b]), np.float64)                       # (out, NC, dim)
            ex.append((J ** 2).sum((0, 2)) * cv[b])
            GL.S = 16; est16.append(np.asarray(GL.masses(pred, ctx[b], *a, jax.random.PRNGKey(7 * b + k)), np.float64))
            GL.S = 1024; estN.append(np.asarray(GL.masses(pred, ctx[b], *a, jax.random.PRNGKey(7 * b + k)), np.float64))
    GL.S = 16; ex, est16, estN = np.array(ex), np.array(est16), np.array(estN)
    rel = np.linalg.norm(estN - ex) / np.linalg.norm(ex)
    check(f"[{arch}] probe estimate (1024 probes) == exact Jacobian mass within 5%", rel < 0.05, f"rel {rel:.3f}")
    d = np.concatenate([LV.ctx_dist_to_targets(ci[b:b + 1], cv[b:b + 1], ti[b:b + 1, k:k + 1], tv[b:b + 1, k:k + 1], vc.grid) for b in range(B) for k in range(ti.shape[1])])
    d0 = np.where(np.isfinite(d), d, 0.0)
    ratio = lambda m: (m * d0).sum() / m.sum() / (d0 * np.isfinite(d)).sum() * np.isfinite(d).sum()
    r_ex, r16 = ratio(ex), ratio(est16)
    check(f"[{arch}] pooled locality ratio with 16 probes within 5% of exact (16 blocks)", abs(r16 / r_ex - 1) < 0.05, f"{r16:.4f} vs {r_ex:.4f}")
    check(f"[{arch}] no mass on padded context slots", float(np.abs(est16 * (~cv.repeat(ti.shape[1], 0))).max()) == 0.0)
    # instrumented forward == model (prediction) for both architectures
    a = (jnp.asarray(ci[0]), jnp.asarray(cv[0]), jnp.asarray(ti[0, 0]), jnp.asarray(tv[0, 0]))
    P1 = LV.forward_instr(pred, ctx[0], *a, vc.grid)[0]; P2 = pred(ctx[0], *a); m = a[3][:, None]
    check(f"[{arch}] instrumented forward == model", float(jnp.max(jnp.abs((P1 - P2) * m)) / jnp.max(jnp.abs(P2 * m))) < 1e-5)
    m1 = (cv.repeat(ti.shape[1], 0) & np.isfinite(d)).astype(np.float64)        # same mask as gradloc.model_stats
    check(f"[{arch}] uniform mass -> locality ratio 1", abs(ratio(m1) - 1) < 1e-12, f"{ratio(m1):.6f}")
    if arch == "resnet":                          # per-node pooled states of the ResNet branch == direct recomputation
        pooled = np.asarray(LV.forward_instr(pred, ctx[0], *a, vc.grid)[1]); h = pred.embed_m(ctx[0], *a); ref = []
        w = np.asarray(a[3], np.float64)
        for j in range(pred.n_sub + 1):
            if j: h = h + pred.scale * pred.f(j - 1, h, None)
            ref.append((np.asarray(h, np.float64)[np.asarray(a[2])] * w[:, None]).sum(0) / w.sum())
        check("[resnet] pooled node states == direct recomputation", np.allclose(pooled, np.array(ref), rtol=1e-4, atol=1e-5))
# production aggregation (gradloc.model_stats) with planted masses on the real encoder and 200 test images
if ROOT:
    import data as D
    vc0, enc, tenc, _ = A.load_encoders(os.path.join(ROOT, "Q1-PhaseA", A.V0_DIR))
    _, _, Xte, _ = D.load_cifar10(root=os.path.join(ROOT, "data"), n_train=-1, n_test=2000, seed=0)
    mk = A.eval_masks(200, vc0, 200); pred = A.make_predictor(vc0, A.ACfg(arch="resnet", depth=2))
    uni = lambda c, ci, cv, ti, tv, k: jnp.asarray(cv, jnp.float32)
    r = GL.model_stats(pred, enc, tenc, vc0, Xte[:200], mk, mass_fn=uni)
    check("model_stats: uniform mass -> pooled and median ratio 1, near share = uniform near share",
          abs(r["locality_ratio_pooled"] - 1) < 1e-9 and abs(r["locality_ratio_median"] - 1) < 1e-9 and abs(r["near_mass_share"] - r["near_uniform_share"]) < 1e-9, str({k: r[k] for k in ("locality_ratio_pooled", "locality_ratio_median", "near_mass_share", "near_uniform_share")}))
    def near_only(c, ci, cv, ti, tv, k):
        d = LV.ctx_dist_to_targets(np.asarray(ci), np.asarray(cv), np.asarray(ti)[:, None], np.asarray(tv)[:, None], vc0.grid)
        return jnp.asarray(np.nan_to_num(d, nan=99.0) <= 1.5, jnp.float32) * jnp.asarray(cv, jnp.float32)
    r2 = GL.model_stats(pred, enc, tenc, vc0, Xte[:200], mk, mass_fn=near_only)
    check("model_stats: mass only within 1.5 -> near share 1, mass only in the first two distance bins, ratio < 1",
          abs(r2["near_mass_share"] - 1) < 1e-9 and sum(r2["mass_share_by_dist"][2:]) == 0 and r2["locality_ratio_pooled"] < 1, str(r2["mass_share_by_dist"]))
else:
    check("model_stats aggregation test needs the project root as argv[1]", False)
print("ALL PASS" if OK[0] else "SOME FAIL"); sys.exit(0 if OK[0] else 1)
