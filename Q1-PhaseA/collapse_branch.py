# Collapse study, step 3 (collapse_prereg.md): restart training from one snapshot with one thing changed.
#   python collapse_branch.py <run dir with watch/> <out dir> --start 2700 --end 2900 --branches control,M,S,G,L,B
# Same data order, optimiser state and schedule as the original run.  One line per step in <out>/<branch>.jsonl; resumes are not supported (a branch
# with a DONE line is skipped, an unfinished one starts again).
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp, equinox as eqx, optax
import train_pred_vit as TP, vit_epc as P, vit_ijepa as V, data as D

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("out"); ap.add_argument("--start", type=int, required=True)
ap.add_argument("--end", type=int, required=True); ap.add_argument("--branches", required=True)
z = ap.parse_args(); os.makedirs(z.out, exist_ok=True)
a = TP.ACfg(**json.load(open(z.run + "/train_log.json"))["cfg"]); k, alpha = TP.ARMS[a.arm]
BR = {"control": {}, "M": dict(alpha=0.0), "S": dict(T=10, g=4), "G": dict(g=100), "L": dict(lr=0.3), "B": dict(m="bp"),
      "T10": dict(T=10), "g4": dict(g=4),        # T10 and g4: the two halves of S
      "C": dict(drop=1.0)}                       # C (amendment 2): leave out predictions whose relaxed states moved by more than their own size
vc, enc, tenc, _ = TP.load_encoders(a.v0_dir); Xtr = D.IMAGE_SETS[vc.dataset](n_train=-1, n_test=2000, seed=0)[0]; spe = len(Xtr) // a.batch
opt, _ = TP.optimiser(a, spe); pred0 = TP.make_predictor(vc, a); st0 = (pred0, opt.init(eqx.filter(pred0, eqx.is_inexact_array)))
load = lambda s: eqx.tree_deserialise_leaves(f"{z.run}/watch/step{s:04d}.eqx", ((st0, jnp.float32(0), jnp.zeros(3)), jnp.int32(0)))
leaves = lambda t: jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_inexact_array))


def batch(it):
    perm = np.random.default_rng([a.seed, it // spe]).permutation(len(Xtr)); rng = np.random.default_rng([a.seed, 1, it])
    im = jnp.asarray(V.standardise(V.augment(rng, Xtr[perm[(it % spe) * a.batch:(it % spe + 1) * a.batch]])))
    m = tuple(jnp.asarray(x) for x in V.sample_masks(rng, a.batch, vc)); ctx, Y = TP.encode(enc, tenc, im, im, m[0], m[1], m[2], vc)
    return ctx, m, Y


@eqx.filter_jit
def grads(p, ctx, ci, cv, ti, tv, Y, al, T, g, drop):   # vit_epc.grads for errors, plus how far each prediction moved; drop > 0 leaves out those that moved more
    N = jnp.sum(tv) * Y.shape[-1]
    def chunk(xs):
        def one(cx, c, v, t, w, y):
            hs, u, _, e, rho = P.epc_core(p, cx, c, v, t, w, y, 1.0, al, T, gn_iters=g, rho_rel=float(k)); row = P._masks(v, w, p)[1]
            h0 = P.feedforward_states(p, cx, c, v, t, w); nn = lambda x: jnp.sqrt(jnp.sum(x ** 2, (1, 2)) + 1e-30)
            return hs, u, e, rho, jnp.max(nn((hs - h0) * row) / nn(h0 * row)), jnp.max(nn(rho * (e + u) * row))
        HS, U, E, R, mv, sg = jax.lax.stop_gradient(jax.vmap(jax.vmap(one, in_axes=(None, None, None, 0, 0, 0)))(*xs))
        keep = jnp.where((drop > 0) & ~(mv <= drop), 0.0, 1.0)
        def L(q):
            f = lambda cx, c, v, t, w, y, h, u, e, r_, kp: kp * P.local_energy(q, cx, c, v, t, w, jnp.where(kp > 0, h, 0.0), jnp.where(kp > 0, u, 0.0), y, r_, jnp.where(kp > 0, e, 0.0))
            return jnp.sum(jax.vmap(jax.vmap(f, in_axes=(None, None, None, 0, 0, 0, 0, 0, 0, 0, 0)))(*xs, HS, U, E, R, keep))
        return eqx.filter_grad(L)(p), R, mv, sg
    gs, R, mv, sg = jax.lax.map(chunk, P._chunked((ctx, ci, cv, ti, tv, Y), a.chunk))
    return jax.tree_util.tree_map(lambda x: x.sum(0) / N, gs), R.ravel(), mv.ravel(), sg.ravel()


def make(b):
    lr = b.get("lr", 1.0)
    @eqx.filter_jit
    def step(p, ost, ctx, ci, cv, ti, tv, Y):
        gb = P.grads(p, ctx, ci, cv, ti, tv, Y, "bp", chunk=a.chunk)[0]
        if b.get("m") == "bp":
            g, aux = gb, (jnp.zeros(1),) * 3
        else:
            g, *aux = grads(p, ctx, ci, cv, ti, tv, Y, b.get("alpha", alpha), b.get("T", a.T), b.get("g", a.gn_iters), b.get("drop", 0.0))
        lg, lb = (jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_inexact_array)) for t in (g, gb)); dot = lambda x, y: sum(jnp.sum(u_ * v_) for u_, v_ in zip(x, y))
        aux = (*aux, jnp.sqrt(dot(lg, lg)), jnp.sqrt(dot(lb, lb)), dot(lg, lb) / jnp.sqrt(dot(lg, lg) * dot(lb, lb) + 1e-60))
        u, ost = opt.update(g, ost, eqx.filter(p, eqx.is_inexact_array))
        return eqx.apply_updates(p, jax.tree_util.tree_map(lambda x: lr * x, u)), ost, aux
    return step


for name in z.branches.split(","):
    f = f"{z.out}/{name}.jsonl"
    if os.path.exists(f) and "DONE" in open(f).read(): print(name, "already done"); continue
    ((p, ost), _, _), n = load(z.start); assert int(n) == z.start; st = make(BR[name]); t0 = time.time(); bad = None
    with open(f, "w") as h:
        for it in range(z.start, z.end):
            ctx, m, Y = batch(it); p, ost, aux = st(p, ost, ctx, *m, Y); rb, mv, sg, gn, gb, co = (np.asarray(x) for x in aux)
            L = float(V.masked_mse(TP.predict(p, ctx, *m), Y, m[3])); r = {"step": it + 1, "loss": L, "rho_med": float(np.median(rb)), "rho_max": float(rb.max()), "gnorm": float(gn), "gnorm_bp": float(gb), "cos_bp": float(co),
                 "move_max": float(np.nanmax(mv)), "n_moved": int(np.sum(~(mv <= 1.0))), "n": len(mv), "sig_max_over_med": float(np.nanmax(sg) / (np.nanmedian(sg) + 1e-30))}
            if name == "control" and (it + 1) % 10 == 0 and os.path.exists(f"{z.run}/watch/step{it + 1:04d}.eqx"):   # distance to the original run
                w = load(it + 1)[0][0][0]; r["rel_dist"] = float(np.sqrt(sum(float(jnp.sum((x - y) ** 2)) for x, y in zip(leaves(p), leaves(w))) / sum(float(jnp.sum(y ** 2)) for y in leaves(w))))
            if L > 0.35 and bad is None: bad = it + 1
            r["sec"] = round(time.time() - t0); h.write(json.dumps(r) + "\n"); h.flush()
            if not np.isfinite(L): bad = bad or it + 1; break
        h.write(json.dumps({"DONE": name, "first_loss_above_0.35": bad}) + "\n")
    print(name, "first loss > 0.35:", bad, "last loss %.4f" % L, "sec", round(time.time() - t0), flush=True)
print("BRANCHES DONE")
