# Why standard PC fails early (failure_prereg.md).
#   python failure_study.py run    <out> --arms bp,std,... --seed 0 [--arch vit|resnet] [--steps 200]
#   python failure_study.py budget <out> --seed 0                  inference-budget test on the saved std models
# One jsonl per arm; finished arms are skipped, unfinished ones start again.
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp, equinox as eqx
import train_pred_vit as TP, vit_epc as P, vit_ijepa as V, data as D

ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("out"); ap.add_argument("--arms", default="bp,std,err,both,hi,prec,ours,rescue")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--arch", default="vit"); ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--batch", type=int, default=256); ap.add_argument("--n", type=int, default=32); ap.add_argument("--pow", type=int, default=50); ap.add_argument("--cg", type=int, default=100); ap.add_argument("--depth", type=int, default=0)
z = ap.parse_args(); O = f"{z.out}/{z.arch}_s{z.seed}"; os.makedirs(O, exist_ok=True)
a = TP.ACfg(arm="spc_u1", depth=z.depth or (10 if z.arch == "vit" else 20), lr=3e-3, seed=z.seed, arch=z.arch, batch=z.batch)
S_, E_ = "spc", "epc"
AR = {"bp": dict(m="bp"), "std": dict(m=S_, rho=1.0), "prec": dict(m=S_, k=4.0), "err": dict(m=E_, rho=1.0), "both": dict(m=E_, k=4.0), "hi": dict(m=E_, rho=1000.0),
      "ours": dict(m=E_, k=4.0, al=1.0, T=10, g=4)}; AR["rescue"] = AR["ours"]
AR["hi5"] = dict(m=E_, rho=1e5); AR["nomult"] = dict(m=E_, k=4.0, T=10, g=4); AR["him"] = dict(m=E_, rho=1000.0, al=1.0); AR["ours20"] = dict(m=E_, k=4.0, al=1.0)      # amendments 1 and 2: nomult = ours without multipliers, him = hi with them; amendment 3: ours20 = ours at T 20, g 12
vc, enc, tenc, _ = TP.load_encoders(a.v0_dir); Xtr = D.IMAGE_SETS[vc.dataset](n_train=-1, n_test=2000, seed=0)[0]; spe = len(Xtr) // 256
opt, _ = TP.optimiser(a, spe); pred0 = TP.make_predictor(vc, a); fl = lambda t: eqx.filter(t, eqx.is_inexact_array); lv = lambda t: jax.tree_util.tree_leaves(fl(t))
grp = TP.leaf_groups(pred0); G = [f"n{j}" for j in range(pred0.n_sub)] + ["embed", "head"]
MS = [s for s in [0, 1, 2, 5, 10, 15, 20] + list(range(30, z.steps + 1, 10)) if s <= z.steps]


def batch(it):                                   # as in train_pred_vit.run
    perm = np.random.default_rng([a.seed, it // spe]).permutation(len(Xtr)); rng = np.random.default_rng([a.seed, 1, it])
    im = jnp.asarray(V.standardise(V.augment(rng, Xtr[perm[(it % spe) * 256:(it % spe + 1) * 256][:a.batch]])))
    m = tuple(jnp.asarray(x) for x in V.sample_masks(rng, a.batch, vc)); ctx, Y = TP.encode(enc, tenc, im, im, m[0], m[1], m[2], vc)
    return ctx, m, Y


mf = tuple(jnp.asarray(x) for x in V.sample_masks(np.random.default_rng([a.seed, 99]), z.n, vc)); imf = jnp.asarray(V.standardise(Xtr[:z.n]))
cf, Yf = TP.encode(enc, tenc, imf, imf, mf[0], mf[1], mf[2], vc)


def g_of(p, B, c, T=None, chunk=32):             # an arm's weight gradient, and the precision it used
    ctx, m, Y = B; T = T or c.get("T", 20)
    if c["m"] == "bp": return P.grads(p, ctx, *m, Y, "bp", chunk=chunk)[0], jnp.zeros(1)
    o = P.grads(p, ctx, *m, Y, c["m"], rho=c.get("rho", 1.0), alpha=c.get("al", 0.0), T=T, chunk=chunk, gn_iters=c.get("g", 12), rho_rel=c.get("k", 0.0), return_rho=True, hv_iters=a.hv_iters)
    return o[0], o[3]


def per_pred(fn, B, chunk=16):                   # fn(cx, ci, cv, ti, tv, y) over all predictions, chunked
    ctx, m, Y = B; F = jax.vmap(jax.vmap(fn, in_axes=(None, None, None, 0, 0, 0)))
    return jax.lax.map(lambda xs: F(*xs), P._chunked((ctx, *m, Y), chunk))


def top(p, cx, ci, cv, ti, tv, iters=z.pow):        # output gain and its output direction v: lambda = |J^T v|^2
    kv, row, tm = P._masks(cv, tv, p); f = lambda e: P._head(p, P.states_from_errors(p, cx, ci, cv, ti, tv, e)[-1], ti) * tm
    e0 = jnp.zeros((p.n_sub, kv.shape[0], p.pos.shape[-1])); _, jvp = jax.linearize(f, e0); _, vjp = jax.vjp(f, e0); un = lambda x: x / (jnp.linalg.norm(x) + 1e-30)
    w = un(jnp.broadcast_to(jnp.linspace(1.0, 2.0, e0[0].size).reshape(e0[0].shape), e0.shape)); w = jax.lax.fori_loop(0, iters, lambda _, w: un(vjp(jvp(w))[0]), w); v = un(jvp(w))
    return jnp.sum(vjp(v)[0] ** 2), v


@eqx.filter_jit
def gain_dir(p, B):                              # gains, and the gradient of mean log gain with respect to the weights (v fixed: first-order exact at an eigenvector)
    ctx, m, Y = B; n = ctx.shape[0] * m[2].shape[1]
    lam, v = per_pred(lambda cx, ci, cv, ti, tv, y: top(p, cx, ci, cv, ti, tv), B); v = jax.lax.stop_gradient(v)
    def L(q, xs, v):
        def one(cx, ci, cv, ti, tv, y, v):
            kv, row, tm = P._masks(cv, tv, q); f = lambda e: P._head(q, P.states_from_errors(q, cx, ci, cv, ti, tv, e)[-1], ti) * tm
            return jnp.log(jnp.sum(jax.vjp(f, jnp.zeros((q.n_sub, kv.shape[0], q.pos.shape[-1])))[1](v)[0] ** 2) + 1e-30)
        return jnp.sum(jax.vmap(jax.vmap(one, in_axes=(None, None, None, 0, 0, 0, 0)))(*xs, v)) / n
    gs = jax.lax.map(lambda t: eqx.filter_grad(L)(p, *t), (P._chunked((ctx, *m, Y), 16), v))
    return lam.ravel(), jax.tree_util.tree_map(lambda x: x.sum(0), gs)


@eqx.filter_jit
def g_end(p, B, c):                              # weight gradient at the linearised end point of inference, eps = -J^T (J J^T + rho)^-1 r, and the solver's residual
    ctx, m, Y = B; N = jnp.sum(m[3]) * Y.shape[-1]
    def solve(cx, ci, cv, ti, tv, y):
        kv, row, tm = P._masks(cv, tv, p); f = lambda e: P._head(p, P.states_from_errors(p, cx, ci, cv, ti, tv, e)[-1], ti) * tm
        e0 = jnp.zeros((p.n_sub, kv.shape[0], p.pos.shape[-1])); yh, jvp = jax.linearize(f, e0); _, vjp = jax.vjp(f, e0); r = yh - y * tm
        lam = P._gn_max(f, e0, 12); rho = jnp.maximum(1.0, lam / c["k"]) if "k" in c else jnp.float32(c["rho"])
        A = lambda v: jvp(vjp(v)[0]) + rho * v; v, _ = jax.scipy.sparse.linalg.cg(A, r, maxiter=z.cg, tol=1e-4); res = jnp.linalg.norm(A(v) - r) / (jnp.linalg.norm(r) + 1e-30)
        e = -vjp(v)[0]; return e, P.states_from_errors(p, cx, ci, cv, ti, tv, e), rho, res
    def chunk(xs):
        e, hs, rho, res = jax.lax.stop_gradient(jax.vmap(jax.vmap(solve, in_axes=(None, None, None, 0, 0, 0)))(*xs))
        L = lambda q: jnp.sum(jax.vmap(jax.vmap(lambda cx, ci, cv, ti, tv, y, e, h, r: P.local_energy(q, cx, ci, cv, ti, tv, h, jnp.zeros_like(e), y, r, e), in_axes=(None, None, None, 0, 0, 0, 0, 0, 0)))(*xs, e, hs, rho))
        return eqx.filter_grad(L)(p), res
    gs, res = jax.lax.map(chunk, P._chunked((ctx, *m, Y), 16))
    return jax.tree_util.tree_map(lambda x: x.sum(0) / N, gs), res.ravel()


@eqx.filter_jit
def g_fix(p, B, c, T=None): return g_of(p, B, c, T, chunk=16)


def stat(x, y):                                  # cosine and size ratio of x to y: whole network and per node (weights that are never trained are left out)
    x, y = [np.concatenate([np.asarray(u, np.float64).ravel() for u, q in zip(lv(t), grp) if q is not None]) for t in (x, y)]
    ix = np.concatenate([np.full(u.size, G.index(q)) for u, q in zip(lv(pred0), grp) if q is not None]); d = lambda u, v: np.bincount(ix, u * v, len(G))
    xy, xx, yy = d(x, y), d(x, x), d(y, y); c = lambda p_, q_, r_: float(p_ / np.sqrt(q_ * r_ + 1e-300))
    return c(xy.sum(), xx.sum(), yy.sum()), float(np.sqrt(xx.sum() / (yy.sum() + 1e-300))), [round(c(*t), 4) for t in zip(xy, xx, yy)], [float(f"{v:.3g}") for v in np.sqrt(xx / (yy + 1e-300))]


sub = lambda x, y: jax.tree_util.tree_map(lambda u, v: u - v, fl(x), fl(y)); qn = lambda x: [float(f"{v:.4g}") for v in np.quantile(np.asarray(x, np.float64), [0.1, 0.5, 0.9])]


def measure(p, last, c, s):
    B = (cf, mf, Yf); lam, h = gain_dir(p, B); gb = g_fix(p, B, AR["bp"])[0]; g, rho = (gb, jnp.zeros(1)) if c["m"] == "bp" else g_fix(p, B, c)
    co, ra, cn, rn = stat(g, gb); r = dict(step=s, loss_fix=float(V.masked_mse(TP.predict(p, cf, *mf), Yf, mf[3])), gain=qn(lam), rho=qn(rho), lam_over_rho=float(np.median(np.asarray(lam)) / max(float(np.median(np.asarray(rho))), 1e-30)),
        cos=co, ratio=ra, cos_node=cn, ratio_node=rn, push=-stat(g, h)[0], push_bp=-stat(gb, h)[0], moved=[float(f"{v:.3g}") for v in stat(sub(p, pred0), pred0)[3]] if s else [0.0] * len(G))
    if last is not None: r["push_done"] = stat(sub(p, last), h)[0]
    if c["m"] != "bp":
        ge, res = g_end(p, B, c); r.update(cos_end=stat(ge, gb)[0], ratio_end=stat(ge, gb)[1], push_end=-stat(ge, h)[0], cg_res=qn(res))
    return r


if z.mode == "run":
    for name in z.arms.split(","):
        f = f"{O}/{name}.jsonl"; c = AR[name]
        if os.path.exists(f) and "DONE" in open(f).read(): print(name, "already done", flush=True); continue
        p, ost, s0, t0 = pred0, opt.init(fl(pred0)), 0, time.time(); last = None
        if name == "rescue": p, ost = eqx.tree_deserialise_leaves(f"{O}/std_state100.eqx", (p, ost)); s0 = 100
        @eqx.filter_jit
        def step(p, ost, B):
            g, rho = g_of(p, B, c); u, ost = opt.update(g, ost, fl(p)); return eqx.apply_updates(p, u), ost, rho
        with open(f, "w") as hd:
            for s in range(s0, z.steps + 1):
                if s in MS or s == s0:
                    r = measure(p, last, c, s); r["sec"] = round(time.time() - t0); last = p; hd.write(json.dumps(r) + "\n"); hd.flush(); eqx.tree_serialise_leaves(f"{O}/{name}_{s:04d}.eqx", p)
                    print(name, s, "loss %.3f gain %.3g l/rho %.3g cos %.3f ratio %.2g push %.3f bp %.3f end: cos %.3f res %.2g sec %d" % (r["loss_fix"], r["gain"][1], r["lam_over_rho"], r["cos"], r["ratio"], r["push"], r["push_bp"], r.get("cos_end", 9), r.get("cg_res", [0, 0])[1], r["sec"]), flush=True)
                if name == "std" and s == 100: eqx.tree_serialise_leaves(f"{O}/std_state100.eqx", (p, ost))
                if s < z.steps:
                    B = batch(s); p, ost, rho = step(p, ost, B)
                    if s < 3 or s % 20 == 0: hd.write(json.dumps({"train_step": s + 1, "train_loss": float(V.masked_mse(TP.predict(p, B[0], *B[1]), B[2], B[1][3]))}) + "\n")
            hd.write(json.dumps({"DONE": name}) + "\n")
elif z.mode == "budget":
    B = (cf, mf, Yf); f = f"{O}/budget.jsonl"; done = {tuple(json.loads(l)["key"]) for l in open(f)} if os.path.exists(f) else set()
    for s in (0, 20, 50, 100, 200):
        p = eqx.tree_deserialise_leaves(f"{O}/std_{s:04d}.eqx", pred0); gb = g_fix(p, B, AR["bp"])[0]
        for nm, Ts in (("err", (20, 80, 320)), ("both", (20, 80, 320)), ("std", (20, 80, 320, 1280)), ("prec", (20, 80, 320, 1280))):
            for T in Ts:
                if (s, nm, T) in done: continue
                co, ra, cn, rn = stat(g_fix(p, B, AR[nm], T)[0], gb); open(f, "a").write(json.dumps(dict(key=[s, nm, T], cos=co, ratio=ra, cos_node=cn, ratio_node=rn)) + "\n"); print(s, nm, T, "cos %.3f ratio %.2g" % (co, ra), flush=True)
print("FAILURE STUDY", z.mode, "DONE")
