# Collapse study: why do single predictions run away?  Exploratory (written after the branches), no training.
#   python collapse_runaway.py <tiny runs dir> <out.json>
# For 512 predictions (128 training images) per model: how far the relaxed states move, with the training's step size and with a quarter of it, the output gain
# at the start and at the end of the relaxation, and the energy after every step.
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp, equinox as eqx
import train_pred_vit as TP, vit_epc as P, vit_ijepa as V, data as D
R, out = sys.argv[1:3]
a = TP.ACfg(**json.load(open(R + "/pc_T20_s1/train_log.json"))["cfg"]); k, alpha = TP.ARMS[a.arm]
vc, enc, tenc, _ = TP.load_encoders(a.v0_dir); X = D.IMAGE_SETS[vc.dataset](n_train=-1, n_test=2000, seed=0)[0]; n = 128
opt, _ = TP.optimiser(a, 390); p0 = TP.make_predictor(vc, a); st0 = (p0, opt.init(eqx.filter(p0, eqx.is_inexact_array)))
snap = lambda s: eqx.tree_deserialise_leaves(f"{R}/pc_T20_s1/watch/step{s:04d}.eqx", ((st0, jnp.float32(0), jnp.zeros(3)), jnp.int32(0)))[0][0][0]
fin = lambda d: eqx.tree_deserialise_leaves(f"{R}/{d}/predictor.eqx", p0)
m = tuple(jnp.asarray(x) for x in V.sample_masks(np.random.default_rng([1, 98]), n, vc)); im = jnp.asarray(V.standardise(X[1000:1000 + n]))
ctx, Y = TP.encode(enc, tenc, im, im, m[0], m[1], m[2], vc)


@eqx.filter_jit
def probe(p, T, g, c):
    def one(cx, ci, cv, ti, tv, y):
        kv, row, tm = P._masks(cv, tv, p); nn = lambda x: jnp.sqrt(jnp.sum(x ** 2, (1, 2)) + 1e-30)
        hs, u, H, e, rho = P.epc_core(p, cx, ci, cv, ti, tv, y, 1.0, alpha, T, c=c, gn_iters=g, rho_rel=float(k), hist=True)
        h0 = P.feedforward_states(p, cx, ci, cv, ti, tv); f = lambda q: P._head(p, P.states_from_errors(p, cx, ci, cv, ti, tv, q)[-1], ti) * tm
        z = jnp.zeros_like(e); E0 = 0.5 * jnp.sum(tm * (f(z) - y) ** 2)
        return dict(mv=jnp.max(nn((hs - h0) * row) / nn(h0 * row)), l0=P._gn_max(f, z, 30), l1=P._gn_max(f, e, 30), rho=rho, H=H / E0)
    F = jax.vmap(jax.vmap(one, in_axes=(None, None, None, 0, 0, 0)))
    r = jax.lax.map(lambda xs: F(*xs), P._chunked((ctx, *m[:2], *m[2:], Y), 32))
    return {a_: v.reshape((-1,) + v.shape[3:]) for a_, v in r.items()}


q = lambda x: [float(f"{v:.3g}") for v in np.quantile(np.asarray(x, np.float64), [0, .1, .5, .9, 1])]
J = {}
for name, p in [(f"T20s1@{s}", lambda s=s: snap(s)) for s in (1600, 1900, 2050, 2120, 2400, 2600)] + [(f"T10s{s} final", lambda s=s: fin(f"pc_T10g4_s{s}")) for s in (0, 1, 2)] + [("BPs1 final", lambda: fin("bp_s1"))]:
    p = p(); o = {}
    for tag, T, g, c in (("20", 20, 12, 1.0), ("10", 10, 4, 1.0), ("20 quarter step", 20, 12, 0.25)):
        r = {a_: np.asarray(v) for a_, v in probe(p, T, g, c).items()}; bad = ~(r["mv"] <= 1.0); o[tag] = dict(n_moved=int(bad.sum()), n=len(bad), move=q(r["mv"]), gain=q(r["l0"]),
            grow=q(r["l1"] / r["l0"]), corr_gain=float(np.corrcoef(np.argsort(np.argsort(r["l0"])), np.argsort(np.argsort(r["mv"])))[0, 1]))
        if bad.any() and (~bad).any():
            o[tag].update(gain_bad=q(r["l0"][bad]), gain_ok=q(r["l0"][~bad]), grow_bad=q((r["l1"] / r["l0"])[bad]), grow_ok=q((r["l1"] / r["l0"])[~bad]),
                          H_bad=[float(f"{x:.3g}") for x in np.median(r["H"][bad], 0)], H_ok=[float(f"{x:.3g}") for x in np.median(r["H"][~bad], 0)])
        print(name, "| T", tag, "| ran away", o[tag]["n_moved"], "| move", o[tag]["move"], "| gain", o[tag]["gain"], "| rank corr %.2f" % o[tag]["corr_gain"],
              *(f"| {a_} {o[tag][a_]}" for a_ in ("gain_bad", "grow_bad", "grow_ok") if a_ in o[tag]), flush=True)
    J[name] = o; json.dump(J, open(out, "w"), indent=1)
print("RUNAWAY DONE")
