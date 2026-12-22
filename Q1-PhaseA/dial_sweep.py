import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp, equinox as eqx
jax.config.update("jax_default_matmul_precision", "highest")
import data as D, vit_ijepa as V, vit_epc as P, train_pred_vit as A
# Precision dial (extra2_prereg.md, part A).  Inference only.   python dial_sweep.py <root> <out.json>
QUICK = os.environ.get("DIAL_QUICK") == "1"           # CPU logic test only
KS = (0.25, 1.0, 4.0, 16.0, 64.0); TS = (5, 10, 20, 40); TX = (80, 160); GI = 12
if QUICK: KS, TS, TX = (1.0, 4.0), (5, 20), (40,)
NB, BS, CH = (1, 4, 4) if QUICK else (4, 32, 32)
CELLS = [(k, al, T) for T in TS for k in KS for al in (1.0, 0.0)] + [(4.0, al, T) for T in TX for al in (1.0, 0.0)]


class K(eqx.Module):                                  # k as a traced value (one compilation per T): stands in for epc_core's rho_rel,
    v: jax.Array                                      # which is only compared with 0 and divides the gain
    def __gt__(self, o): return True
    def __rtruediv__(self, lam): return lam / self.v


def fl(g):
    return jnp.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(eqx.filter(g, eqx.is_inexact_array))])


@eqx.filter_jit
def bp_grad(p, ctx, m, Y):
    return fl(P.grads(p, ctx, *m, Y, "bp", chunk=CH)[0])


@eqx.filter_jit
def pc_grad(p, ctx, m, Y, alpha, T, k):               # the training rule's weight update; T static
    g, _, en, rb = P.grads(p, ctx, *m, Y, "epc", rho=jnp.float32(1.0), alpha=alpha, T=T, chunk=CH, gn_iters=GI, rho_rel=k, return_rho=True)
    return fl(g), rb


def per_pred(f, ctx, m, Y):                           # f over images (sequential) and their target blocks
    def img(a):
        cx, ci, cv, ti, tv, y = a
        return jax.vmap(lambda t1, t2, y1: f(cx, ci, cv, t1, t2, y1))(ti, tv, y)
    return jax.lax.map(img, (ctx, *m, Y), batch_size=8 if not QUICK else 2)


def bp_errors(p, cx, ci, cv, ti, tv, y):              # BP's node errors dL/d eps_j at eps = 0, L = 1/2 ||yhat - y||^2
    kv, row, tm = P._masks(cv, tv, p); z = jnp.zeros((p.n_sub, kv.shape[0], p.pos.shape[-1]))
    L = lambda e: 0.5 * jnp.sum(tm * (P._head(p, P.states_from_errors(p, cx, ci, cv, ti, tv, e)[-1], ti) - y) ** 2)
    return jax.grad(L)(z) * row


@eqx.filter_jit
def node_cos(p, ctx, m, Y, alpha, T, k):
    def one(cx, ci, cv, ti, tv, y):
        _, u, _, e, rho = P.epc_core(p, cx, ci, cv, ti, tv, y, jnp.float32(1.0), alpha, T, gn_iters=GI, rho_rel=k)
        row = P._masks(cv, tv, p)[1]; s = -(e + u * row); d = bp_errors(p, cx, ci, cv, ti, tv, y)
        return jnp.sum(s * d) / (jnp.linalg.norm(s) * jnp.linalg.norm(d) + 1e-30), rho
    return per_pred(one, ctx, m, Y)


@eqx.filter_jit
def gain50(p, ctx, m, Y):
    return per_pred(lambda cx, ci, cv, ti, tv, y: P.gain(p, cx, ci, cv, ti, tv, 50), ctx, m, Y)


def main(root, out):
    RV = os.path.join(root, "Q1-PhaseA/runs_vit"); SA = os.path.join(RV, "stageA")
    vc, enc, tenc, _ = A.load_encoders(os.path.join(RV, "v0_d6_s0"))
    Xtr = D.load_cifar10(root=os.path.join(root, "data"), n_train=-1, n_test=2000, seed=0)[0]
    load = lambda d: (lambda a: eqx.tree_deserialise_leaves(d + "/predictor.eqx", A.make_predictor(vc, a)))(
        A.ACfg(**{k: v for k, v in json.load(open(d + "/report.json"))["cfg"].items() if k in A.ACfg.__dataclass_fields__}))
    ck = {f"gm_s{s}": f"{SA}/epc_alm_blk4_d10_lr3e-3_e25_full_s{s}_T20g12" for s in (0, 1, 2)}
    ck.update({f"bp_s{s}": f"{SA}/bp_d10_lr3e-3_e25_full_s{s}" for s in (0, 1, 2)}); ck["init_s0"] = None
    if QUICK: ck = {"gm_s0": ck["gm_s0"], "init_s0": None}
    rng = np.random.default_rng([0, 99]); batches = []                     # rho_screen.py's batches
    for b in range(NB):
        Xb = jnp.asarray(V.standardise(Xtr[BS * b:BS * (b + 1)])); m = tuple(jnp.asarray(x) for x in V.sample_masks(rng, BS, vc))
        ctx, Y = A.encode(enc, tenc, Xb, Xb, m[0], m[1], m[2], vc); batches.append((ctx, m, Y))
    res = json.load(open(out + ".partial")) if os.path.exists(out + ".partial") else {}
    cosf = lambda a, b: float(np.asarray(a, np.float64) @ np.asarray(b, np.float64) / (np.linalg.norm(np.asarray(a, np.float64)) * np.linalg.norm(np.asarray(b, np.float64)) + 1e-300))
    for cn, d in ck.items():
        if cn in res: continue
        t0 = time.time(); p = A.make_predictor(vc, A.ACfg(arm="bp", depth=10)) if d is None else load(d)
        gb = [np.asarray(bp_grad(p, *b)) for b in batches]; lam = np.concatenate([np.asarray(gain50(p, *b)).ravel() for b in batches]); r = {"gain50": lam.tolist(), "cells": {}}
        upd = {}
        for k, al, T in CELLS:
            G, NC, RH = [], [], []
            for b in batches:
                g, _ = pc_grad(p, *b, jnp.float32(al), T, K(jnp.float32(k))); c, rh = node_cos(p, *b, jnp.float32(al), T, K(jnp.float32(k)))
                G.append(np.asarray(g)); NC.append(np.asarray(c).ravel()); RH.append(np.asarray(rh).ravel())
            nc, rh = np.concatenate(NC).astype(float), np.concatenate(RH).astype(float); kap = 1.0 + lam / rh; bd = 2 * np.sqrt(kap) / (kap + 1)
            upd[(k, al, T)] = G; print("CELL", cn, k, al, T, round(time.time() - t0), "s", flush=True)
            r["cells"][f"k{k:g}_m{int(al)}_T{T}"] = {"k": k, "mult": int(al), "T": T, "cos_bp": float(np.mean([cosf(x, y) for x, y in zip(G, gb)])),
                "cos_bp_batches": [cosf(x, y) for x, y in zip(G, gb)], "size": float(np.mean([np.linalg.norm(x) / np.linalg.norm(y) for x, y in zip(G, gb)])),
                "node_cos": nc.tolist(), "bound": bd.tolist(), "rho": rh.tolist(), "frac_ge_bound": float(np.mean(nc >= bd - 0.01)), "finite": bool(np.all(np.isfinite(nc)) and all(np.all(np.isfinite(x)) for x in G))}
        for (k, al, T), G in upd.items():
            r["cells"][f"k{k:g}_m{int(al)}_T{T}"]["cos_T20"] = float(np.mean([cosf(x, y) for x, y in zip(G, upd[(k, al, 20)])]))
        r["sec"] = round(time.time() - t0); res[cn] = r; json.dump(res, open(out + ".tmp", "w")); os.replace(out + ".tmp", out + ".partial")
        for n, c in r["cells"].items():
            print("DIAL", cn, n, "cos_bp %.4f cos_T20 %.4f size %.3f node med %.4f min %.4f bound med %.4f ok %.3f" % (c["cos_bp"], c["cos_T20"], c["size"], np.median(c["node_cos"]), min(c["node_cos"]), np.median(c["bound"]), c["frac_ge_bound"]), flush=True)
        print("DIAL", cn, "sec", r["sec"], flush=True)
    dec = {} if QUICK else readings(res)
    json.dump({"res": res, "readings": dec, "quick": QUICK}, open(out, "w")); print("READINGS", json.dumps(dec, indent=1), flush=True)


def readings(res):                                    # extra2_prereg.md part A, applied as written
    gm, bp = ["gm_s0", "gm_s1", "gm_s2"], ["bp_s0", "bp_s1", "bp_s2"]; c = lambda s, n: res[s]["cells"][n]; out = {}
    ref = {"gm_s0": 0.957, "gm_s1": 0.874, "gm_s2": 0.940, "bp_s0": 0.996}
    chk = {s: c(s, "k4_m1_T20")["cos_bp"] for s in ref}; out["check"] = {"values": chk, "pass": all(abs(chk[s] - v) <= 0.03 for s, v in ref.items())}
    out["all_finite"] = all(x["finite"] for s in gm + bp for x in res[s]["cells"].values())
    fails, fr = [], {}
    for kind, ss in (("gain-matched", gm), ("BP", bp)):
        for n, x in res[ss[0]]["cells"].items():
            if x["mult"]: continue
            f = float(np.mean(np.concatenate([np.array(c(s, n)["node_cos"]) >= np.array(c(s, n)["bound"]) - 0.01 for s in ss]))); fr[f"{kind} {n}"] = f
            if not f >= 0.95: fails.append(f"{kind} {n}")
    out["1_bound"] = {"frac": fr, "failing_cells": fails, "reading": "the linear bound held on the trained nonlinear predictors" if not fails else "the linear bound does not describe the trained predictors in these settings"}
    d = [c(s, "k4_m1_T160")["cos_bp"] - c(s, "k4_m1_T20")["cos_bp"] for s in gm]; m = float(np.mean(d))
    out["2_convergence"] = {"diff_T160_T20": d, "mean": m, "reading": "more inference steps move the update towards BP's gradient" if m >= 0.02 and min(d) >= -0.02 else "more steps do not bring it closer in practice" if m <= 0 else "unclear"}
    out["3_shorter"] = {f"T{T}": {"cos_T20": {s: c(s, f"k4_m1_T{T}")["cos_T20"] for s in gm + bp}, "reading": "at trained checkpoints the update is unchanged" if all(c(s, f"k4_m1_T{T}")["cos_T20"] >= 0.99 for s in gm + bp) else "shorter inference changes the update"} for T in (5, 10)}
    out["4_dial"] = {kind: {f"m{al}": {f"k{k:g}": float(np.mean([c(s, f"k{k:g}_m{al}_T20")["cos_bp"] for s in ss])) for k in KS} for al in (1, 0)} for kind, ss in (("gain-matched", gm), ("BP", bp))}
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
