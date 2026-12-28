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
      "T10": dict(T=10), "g4": dict(g=4)}        # T10 and g4: the two halves of S
vc, enc, tenc, _ = TP.load_encoders(a.v0_dir); Xtr = D.IMAGE_SETS[vc.dataset](n_train=-1, n_test=2000, seed=0)[0]; spe = len(Xtr) // a.batch
opt, _ = TP.optimiser(a, spe); pred0 = TP.make_predictor(vc, a); st0 = (pred0, opt.init(eqx.filter(pred0, eqx.is_inexact_array)))
load = lambda s: eqx.tree_deserialise_leaves(f"{z.run}/watch/step{s:04d}.eqx", ((st0, jnp.float32(0), jnp.zeros(3)), jnp.int32(0)))
leaves = lambda t: jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_inexact_array))


def batch(it):
    perm = np.random.default_rng([a.seed, it // spe]).permutation(len(Xtr)); rng = np.random.default_rng([a.seed, 1, it])
    im = jnp.asarray(V.standardise(V.augment(rng, Xtr[perm[(it % spe) * a.batch:(it % spe + 1) * a.batch]])))
    m = tuple(jnp.asarray(x) for x in V.sample_masks(rng, a.batch, vc)); ctx, Y = TP.encode(enc, tenc, im, im, m[0], m[1], m[2], vc)
    return ctx, m, Y


def make(b):
    lr = b.get("lr", 1.0)
    @eqx.filter_jit
    def step(p, ost, ctx, ci, cv, ti, tv, Y):
        if b.get("m") == "bp":
            g, rb = P.grads(p, ctx, ci, cv, ti, tv, Y, "bp", chunk=a.chunk)[0], jnp.zeros(1)
        else:
            g, _, _, rb = P.grads(p, ctx, ci, cv, ti, tv, Y, "epc", rho=1.0, alpha=b.get("alpha", alpha), T=b.get("T", a.T), chunk=a.chunk,
                                  gn_iters=b.get("g", a.gn_iters), rho_rel=float(k), return_rho=True)
        u, ost = opt.update(g, ost, eqx.filter(p, eqx.is_inexact_array))
        return eqx.apply_updates(p, jax.tree_util.tree_map(lambda x: lr * x, u)), ost, rb, optax.global_norm(eqx.filter(g, eqx.is_inexact_array))
    return step


for name in z.branches.split(","):
    f = f"{z.out}/{name}.jsonl"
    if os.path.exists(f) and "DONE" in open(f).read(): print(name, "already done"); continue
    ((p, ost), _, _), n = load(z.start); assert int(n) == z.start; st = make(BR[name]); t0 = time.time(); bad = None
    with open(f, "w") as h:
        for it in range(z.start, z.end):
            ctx, m, Y = batch(it); p, ost, rb, gn = st(p, ost, ctx, *m, Y)
            L = float(V.masked_mse(TP.predict(p, ctx, *m), Y, m[3])); rb = np.asarray(rb); r = {"step": it + 1, "loss": L, "rho_med": float(np.median(rb)), "rho_max": float(rb.max()), "gnorm": float(gn)}
            if name == "control" and (it + 1) % 10 == 0 and os.path.exists(f"{z.run}/watch/step{it + 1:04d}.eqx"):   # distance to the original run
                w = load(it + 1)[0][0][0]; r["rel_dist"] = float(np.sqrt(sum(float(jnp.sum((x - y) ** 2)) for x, y in zip(leaves(p), leaves(w))) / sum(float(jnp.sum(y ** 2)) for y in leaves(w))))
            if L > 0.35 and bad is None: bad = it + 1
            r["sec"] = round(time.time() - t0); h.write(json.dumps(r) + "\n"); h.flush()
            if not np.isfinite(L): bad = bad or it + 1; break
        h.write(json.dumps({"DONE": name, "first_loss_above_0.35": bad}) + "\n")
    print(name, "first loss > 0.35:", bad, "last loss %.4f" % L, "sec", round(time.time() - t0), flush=True)
print("BRANCHES DONE")
