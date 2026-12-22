# Validity check of dial_sweep.node_cos: with the residual scaled down the problem is linear and the bound is a theorem.
import os, sys; os.environ["DIAL_QUICK"] = "1"; ROOT = sys.argv[1]; sys.path.insert(0, os.path.join(ROOT, "Q1-PhaseA"))
import numpy as np, jax, jax.numpy as jnp, dial_sweep as S
A, V, D = S.A, S.V, S.D
vc, enc, tenc, _ = A.load_encoders(os.path.join(ROOT, "Q1-PhaseA/runs_vit/v0_d6_s0"))
X = D.load_cifar10(root=os.path.join(ROOT, "data"), n_train=-1, n_test=2000, seed=0)[0]
rng = np.random.default_rng([0, 99]); Xb = jnp.asarray(V.standardise(X[:4])); m = tuple(jnp.asarray(x) for x in V.sample_masks(rng, 4, vc))
ctx, Y = A.encode(enc, tenc, Xb, Xb, m[0], m[1], m[2], vc); p = A.make_predictor(vc, A.ACfg(arm="bp", depth=10)); Pr = A.predict(p, ctx, *m); lam = np.asarray(S.gain50(p, ctx, m, Y)).ravel()
for sc in (1.0, 0.1, 0.01):
    for k in (1.0, 4.0):
        c, rh = S.node_cos(p, ctx, m, Pr + sc * (Y - Pr), jnp.float32(0.0), 20, S.K(jnp.float32(k))); c, rh = np.asarray(c).ravel(), np.asarray(rh).ravel(); kap = 1 + lam / rh; bd = 2 * np.sqrt(kap) / (kap + 1)
        print("residual x", sc, "k", k, "node cos min %.4f med %.4f, bound max %.4f, holds %.2f" % (c.min(), np.median(c), bd.max(), np.mean(c >= bd - 1e-3)), flush=True)
