import json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp, equinox as eqx
jax.config.update("jax_default_matmul_precision", "highest")
import data as D, vit_ijepa as V, train_pred_vit as A, latent_vit as LV
# Gradient-based context locality for both predictor architectures (attention locality has no conv analogue).  Per
# (image, target block), the mass of visible context token c is m_c = ||d(valid predictions)/d(ctx_c)||_F^2, estimated with S
# Rademacher probes (E||J^T u||^2 = ||J||_F^2).  Locality = mass-weighted mean distance of context to the nearest target patch,
# divided by its unweighted mean (lower = more local); near share = mass within 1.5 patches.  Clean test set, every model in the
# latent run lists.  python gradloc.py <root> <out.json> <latent_dir>:<arch>:<depth>[,<depth>] ...   (S = 16)
ROOT, OUT = sys.argv[1], sys.argv[2]; SPECS = sys.argv[3:]; S = 16; BS = 200
SHA = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()


def masses(pred, c, ci, cv, ti, tv, key):
    """(NC,) estimated ||J_c||_F^2 for one image and one target block."""
    f = lambda z: pred(z, ci, cv, ti, tv) * tv[:, None]
    _, vjp = jax.vjp(f, c)
    u = jax.random.rademacher(key, (S,) + jax.eval_shape(f, c).shape, dtype=c.dtype) * tv[None, :, None]
    g = jax.vmap(lambda uu: vjp(uu)[0])(u)                                    # (S, NC, dim)
    return jnp.mean(jnp.sum(g ** 2, -1), 0) * cv


def model_stats(pred, enc, tenc, vc, X, masks, mass_fn=None):
    fn = mass_fn or eqx.filter_jit(jax.vmap(lambda c, ci, cv, ti, tv, k: masses(pred, c, ci, cv, ti, tv, k)))
    num = den = unum = uden = near = unear = 0.0; ratios = []; bins = np.zeros((2, len(LV.DBINS)))
    for i, (ci, cv, ti, tv) in enumerate(masks):
        Xb = jnp.asarray(V.standardise(X[i * BS:(i + 1) * BS]))
        ctx, _ = A.encode(enc, tenc, Xb, Xb, jnp.asarray(ci), jnp.asarray(cv), jnp.asarray(ti), vc)
        for k in range(ti.shape[1]):
            keys = jax.random.split(jax.random.PRNGKey(1000 * i + k), len(ci))
            m = np.asarray(fn(ctx, jnp.asarray(ci), jnp.asarray(cv), jnp.asarray(ti[:, k]), jnp.asarray(tv[:, k]), keys), np.float64)
            d = LV.ctx_dist_to_targets(ci, cv, ti[:, k:k + 1], tv[:, k:k + 1], vc.grid)          # (B, NC), nan where invalid
            ok = cv & np.isfinite(d); d0 = np.where(ok, d, 0.0); m = np.where(ok, m, 0.0); w = ok.astype(np.float64)
            num += (m * d0).sum(); den += m.sum(); unum += (w * d0).sum(); uden += w.sum()
            near += (m * (d0 <= 1.5) * ok).sum(); unear += ((d0 <= 1.5) * ok).sum()
            r = ((m * d0).sum(1) / np.maximum(m.sum(1), 1e-300)) / np.maximum((w * d0).sum(1) / np.maximum(w.sum(1), 1), 1e-300)
            ratios.append(r[(m.sum(1) > 0) & (w.sum(1) > 1)])
            lo = 0.0
            for j, hi in enumerate(LV.DBINS):
                sel = ok & (d0 > lo) & (d0 <= hi); bins[0, j] += (m * sel).sum(); bins[1, j] += sel.sum(); lo = hi
    R = np.concatenate(ratios)
    return {"locality_ratio_pooled": float((num / den) / (unum / uden)), "locality_ratio_median": float(np.median(R)),
            "locality_ratio_mean": float(np.mean(R)), "near_mass_share": float(near / den), "near_uniform_share": float(unear / uden),
            "mass_share_by_dist": (bins[0] / bins[0].sum()).tolist(), "token_share_by_dist": (bins[1] / bins[1].sum()).tolist(),
            "dist_bins": list(LV.DBINS), "n_blocks": int(len(R))}


def main():
    vc, enc, tenc, _ = A.load_encoders(os.path.join(ROOT, "Q1-PhaseA", A.V0_DIR))
    _, _, Xte, _ = D.load_cifar10(root=os.path.join(ROOT, "data"), n_train=-1, n_test=2000, seed=0); masks = A.eval_masks(len(Xte), vc, BS)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if res.get("sha") != SHA or res.get("S") != S: res = {"sha": SHA, "S": S, "rows": {}}
    for spec in SPECS:
        ld, arch, ds = spec.split(":"); SA = os.path.join(ROOT, "Q1-PhaseA/runs_vit/stageA" + ("_rn" if arch == "resnet" else ""))
        for depth in (int(x) for x in ds.split(",")):
            for name, arm, seed in json.load(open(os.path.join(ld, f"runs_d{depth}.json")))["runs"]:
                key = f"{arch}|{name}"
                if key in res["rows"]: continue
                t0 = time.time()
                if arm == "init":
                    pred = A.make_predictor(vc, A.ACfg(arm="bp", depth=depth, seed=0, arch=arch))
                else:
                    cfg = json.load(open(os.path.join(SA, name, "report.json")))["cfg"]; a = A.ACfg(**{k: v for k, v in cfg.items() if k in A.ACfg.__dataclass_fields__})
                    assert a.arch == arch, (name, a.arch, arch)
                    pred = eqx.tree_deserialise_leaves(os.path.join(SA, name, "predictor.eqx"), A.make_predictor(vc, a))
                r = model_stats(pred, enc, tenc, vc, Xte, masks); r.update(arch=arch, run=name, arm=arm, seed=seed, depth=depth, sec=round(time.time() - t0))
                res["rows"][key] = r; LV.dump(res, OUT)
                print("DONE", key, round(r["locality_ratio_pooled"], 4), round(r["near_mass_share"], 4), r["sec"], flush=True)
    print("ALL DONE", len(res["rows"]), flush=True)


if __name__ == "__main__":
    main()
