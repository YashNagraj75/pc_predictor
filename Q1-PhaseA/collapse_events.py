# Collapse study, step 2 (collapse_prereg.md, amendment 1): what changes first?  No training.
#   python collapse_events.py <run dir with watch/> <BP run dir, same seed> <out.jsonl> --from 1600 --to 3000 [--every 10]
# Per snapshot: the training loss on the batch just trained on (as in the logs) next to that of the finished BP model on the same batch;
# everything else on one fixed batch of training images, so that it changes only with the weights.
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp, equinox as eqx
import train_pred_vit as TP, vit_epc as P, vit_ijepa as V, data as D

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("bp"); ap.add_argument("out")
ap.add_argument("--from", dest="lo", type=int, default=1600); ap.add_argument("--to", dest="hi", type=int, default=3000)
ap.add_argument("--every", type=int, default=10); ap.add_argument("--n", type=int, default=64)
ap.add_argument("--first", default="")           # ranges to do first, e.g. 2600-2800,2000-2400
z = ap.parse_args()
c = json.load(open(z.run + "/train_log.json"))["cfg"]; a = TP.ACfg(**c); k, alpha = TP.ARMS[a.arm]
vc, enc, tenc, _ = TP.load_encoders(a.v0_dir)
Xtr = D.IMAGE_SETS[vc.dataset](n_train=-1, n_test=2000, seed=0)[0]; spe = len(Xtr) // a.batch
opt, _ = TP.optimiser(a, spe); pred0 = TP.make_predictor(vc, a); st0 = (pred0, opt.init(eqx.filter(pred0, eqx.is_inexact_array)))
bp = eqx.tree_deserialise_leaves(z.bp + "/predictor.eqx", pred0)
grp = TP.leaf_groups(pred0); G = [f"n{j}" for j in range(pred0.n_sub)] + ["embed", "head"]
load = lambda f: eqx.tree_deserialise_leaves(f, ((st0, jnp.float32(0), jnp.zeros(3)), jnp.int32(0)))


def batch(it):                                   # the training batch of step it (0-based), as in train_pred_vit.run
    perm = np.random.default_rng([a.seed, it // spe]).permutation(len(Xtr)); rng = np.random.default_rng([a.seed, 1, it])
    im = jnp.asarray(V.standardise(V.augment(rng, Xtr[perm[(it % spe) * a.batch:(it % spe + 1) * a.batch]])))
    m = tuple(jnp.asarray(x) for x in V.sample_masks(rng, a.batch, vc)); ctx, Y = TP.encode(enc, tenc, im, im, m[0], m[1], m[2], vc)
    return ctx, m, Y


rf = np.random.default_rng([a.seed, 99]); mf = tuple(jnp.asarray(x) for x in V.sample_masks(rf, z.n, vc))
im = jnp.asarray(V.standardise(Xtr[:z.n])); cf, Yf = TP.encode(enc, tenc, im, im, mf[0], mf[1], mf[2], vc)


@eqx.filter_jit
def probe(p, cx, ci, cv, ti, tv, Y):
    def one(cx, ci, cv, ti, tv, y):
        kv, row, tm = P._masks(cv, tv, p); n = kv.sum()
        hs, u, en, e, rho = P.epc_core(p, cx, ci, cv, ti, tv, y, 1.0, alpha, a.T, gn_iters=a.gn_iters, rho_rel=float(k))
        h0 = P.feedforward_states(p, cx, ci, cv, ti, tv)
        yh = lambda q: P._head(p, P.states_from_errors(p, cx, ci, cv, ti, tv, q)[-1], ti)
        d_bp = jax.grad(lambda q: 0.5 * jnp.sum(tm * (yh(q) - y) ** 2))(jnp.zeros_like(e)) * row          # BP's signal at every node
        d_pc = -rho * (e + u) * row                                                                         # the signal that PC's weight update uses
        nn = lambda x: jnp.sqrt(jnp.sum(x ** 2, (1, 2)) + 1e-30)
        size = jnp.sum((h0 * row) ** 2, (1, 2)) / n / h0.shape[-1]                                           # mean squared entry per token
        mean = jnp.sum(h0 * row, 1) / n; shared = jnp.sum(mean ** 2, -1) / (jnp.sum((h0 * row) ** 2, (1, 2)) / n)
        return dict(lam12=rho * k, lam100=P.gain(p, cx, ci, cv, ti, tv, 100), rho=rho, size=size, shared=shared, eps=nn(e), u=nn(u), dbp=nn(d_bp), dpc=nn(d_pc),
                    dcos=jnp.sum(d_bp * d_pc, (1, 2)) / (nn(d_bp) * nn(d_pc)), move=nn((hs - h0) * row) / nn(h0 * row),
                    err0=0.5 * jnp.sum(tm * (yh(jnp.zeros_like(e)) - y) ** 2), err1=0.5 * jnp.sum(tm * (P._head(p, hs[-1], ti) - y) ** 2))
    f = jax.vmap(jax.vmap(one, in_axes=(None, None, None, 0, 0, 0)))
    return jax.tree_util.tree_map(lambda x: x.reshape((-1,) + x.shape[3:]), jax.lax.map(lambda xs: f(*xs), P._chunked((cx, ci, cv, ti, tv, Y), 32)))


@eqx.filter_jit
def upd(p, cx, ci, cv, ti, tv, Y):
    gb = P.grads(p, cx, ci, cv, ti, tv, Y, "bp", chunk=32)[0]
    gp = P.grads(p, cx, ci, cv, ti, tv, Y, "epc", rho=1.0, alpha=alpha, T=a.T, chunk=32, gn_iters=a.gn_iters, rho_rel=float(k))[0]
    L = lambda t: jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_inexact_array)); lb, lp, lw = L(gb), L(gp), L(p)
    s = lambda x, y, g: sum((jnp.sum(u_ * v_) for u_, v_, q in zip(x, y, grp) if q == g), jnp.float32(0))
    return jnp.stack([jnp.stack([s(lb, lb, g), s(lp, lp, g), s(lb, lp, g), s(lw, lw, g)]) for g in G])


loss = lambda p, B: float(V.masked_mse(TP.predict(p, B[0], *B[1]), B[2], B[1][3]))
out = open(z.out, "a"); done = {json.loads(l)["step"] for l in open(z.out)}; t0 = time.time()
q = lambda x: [float(f"{v:.4g}") for v in np.quantile(np.asarray(x, np.float64), [0, .1, .5, .9, 1])]
order = [s for r in z.first.split(",") if r for s in range(*[int(v) + i for i, v in enumerate(r.split("-"))], z.every)] + list(range(z.lo, z.hi + 1, z.every))
for s in dict.fromkeys(order):
    f = f"{z.run}/watch/step{s:04d}.eqx"
    if s in done or not os.path.exists(f): continue
    (st, _, _), n = load(f); assert int(n) == s; p = st[0]; B = batch(s - 1)
    r = {kk: np.asarray(v) for kk, v in probe(p, cf, *mf, Yf).items()}; M = np.asarray(upd(p, cf, *mf, Yf), np.float64); T_ = M[:, :3].sum(0)
    Pf = np.asarray(TP.predict(p, cf, *mf)); w = np.asarray(mf[3])[..., None]; Z = Pf[np.broadcast_to(w, Pf.shape)].reshape(-1, Pf.shape[-1])
    row = {"step": s, "loss": loss(p, B), "loss_bpfinal": loss(bp, B), "loss_fix": float(V.masked_mse(jnp.asarray(Pf), Yf, mf[3])),
           "gain": q(r["lam100"]), "gain12": q(r["lam12"]), "under": q(r["lam12"] / np.maximum(r["lam100"], 1e-30)), "rho": q(r["rho"]),
           "size": [float(f"{x:.4g}") for x in r["size"].mean(0)], "shared": [round(float(x), 4) for x in r["shared"].mean(0)],
           "sig_cos": q(r["dcos"].mean(1)), "sig_cos_node": [round(float(x), 4) for x in np.median(r["dcos"], 0)],
           "sig_ratio": q(r["dpc"].max(1) / np.maximum(r["dbp"].max(1), 1e-30)), "top_share": float((r["dpc"] ** 2).sum(1).max() / (r["dpc"] ** 2).sum()),
           "eps_max": float(r["eps"].max()), "u_max": float(r["u"].max()), "move": q(r["move"].max(1)), "err_ratio": q(r["err1"] / np.maximum(r["err0"], 1e-30)),
           "cos": float(T_[2] / np.sqrt(T_[0] * T_[1] + 1e-60)), "ratio": float(np.sqrt(T_[1] / (T_[0] + 1e-60))), "g_bp": float(np.sqrt(T_[0])), "g_pc": float(np.sqrt(T_[1])),
           "cos_node": {g: round(float(m[2] / np.sqrt(m[0] * m[1] + 1e-60)), 4) for g, m in zip(G, M)}, "wnorm": {g: round(float(np.sqrt(m[3])), 4) for g, m in zip(G, M)},
           "out_std": float(Z.std(0).mean()), "sec": round(time.time() - t0)}
    out.write(json.dumps(row) + "\n"); out.flush()
    print(s, *(f"{kk} {row[kk]:.4g}" for kk in ("loss", "loss_bpfinal", "loss_fix", "cos", "ratio", "top_share", "out_std")), "gain", row["gain"], "size_max %.3g" % max(row["size"]), "sec", row["sec"], flush=True)
print("EVENTS DONE")
