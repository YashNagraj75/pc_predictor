import glob, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Tier-1 checks for the ICML draft (wiki: Method - Precision rho ablation; 2026-12-16).  Inference only.
#   python tier1_analysis.py <root> <mode> <arch vit|resnet> <depth> <outdir> [target]
#   disp:    per node, |W - W0| / |W0| against the model's own init, CKA to its own init and to BP seed 0, and the rise in
#            clean nmse when that node alone is reset to its init (is a "diverged" middle layer trained or just untrained?)
#   noise:   pixel-noise sweep, sigma in {0.05, 0.1, 0.2, 0.4}; sigma 0.2 must reproduce report.json
#   epochs:  clean nmse of every epoch checkpoint of the tier-1 BP runs; the epoch nearest <target> -> matched_d<depth>.json
#   latent:  latent_vit.analyse on the tier-1 models (bp_gn99 finals and the matched BP checkpoints)
ROOT, MODE, ARCH, DEPTH, OUT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
os.environ["ARCH"] = ARCH
import numpy as np, jax, jax.numpy as jnp, equinox as eqx
jax.config.update("jax_default_matmul_precision", "highest")
import data as D, vit_ijepa as V, train_pred_vit as A, latent_vit as L
SIGMAS = (0.05, 0.1, 0.2, 0.4)
RV = os.path.join(ROOT, "Q1-PhaseA/runs_vit")
SA = os.path.join(RV, "stageA" + ("_rn" if ARCH == "resnet" else ""))
T1 = os.path.join(RV, "tier1" + ("_rn" if ARCH == "resnet" else ""))
LAT = os.path.join(RV, "latent" + ("_rn" if ARCH == "resnet" else ""))
os.makedirs(OUT, exist_ok=True)


def cfg_of(d):
    f = os.path.join(d, "report.json") if os.path.exists(os.path.join(d, "report.json")) else os.path.join(d, "train_log.json")
    c = json.load(open(f))["cfg"]; return A.ACfg(**{k: v for k, v in c.items() if k in A.ACfg.__dataclass_fields__})


def load(vc, d, eqx_path=None):
    a = cfg_of(d); p = eqx.tree_deserialise_leaves(eqx_path or os.path.join(d, "predictor.eqx"), A.make_predictor(vc, a)); return a, p


def finals():                                    # (name, run dir, weights file or None, arm, seed)
    out = []
    for d in sorted(glob.glob(f"{SA}/bp_d{DEPTH}_lr3e-3_e25_full_s*")) + sorted(glob.glob(f"{SA}/epc_alm_blk4_d{DEPTH}_lr*_e25_full_s*_*")) \
            + sorted(glob.glob(f"{SA}/spc_u1_d{DEPTH}_lr*_e25_full_s*_*")) + sorted(glob.glob(f"{T1}/bp_gn99_d{DEPTH}_lr*_e25_full_s*")):
        if os.path.isdir(d) and os.path.exists(d + "/report.json") and os.path.exists(d + "/predictor.eqx"):
            a = cfg_of(d); out.append((os.path.basename(d), d, None, a.arm, a.seed))
    mf = os.path.join(OUT, f"matched_d{DEPTH}.json")
    if os.path.exists(mf):                       # BP checkpoints at PC's clean error
        for m in json.load(open(mf))["matched"]:
            out.append((m["name"], m["run_dir"], m["path"], "bp_matched", m["seed"]))
    return out


def node_keys(p, j):                             # the parameters of PC node j (transformer: one sublayer; ResNet: one block)
    if hasattr(p, "embed_m"):
        return lambda m: m.blocks[j]
    b = j // 2
    return (lambda m: (m.blocks[b].ln1, m.blocks[b].qkv, m.blocks[b].proj)) if j % 2 == 0 else (lambda m: (m.blocks[b].ln2, m.blocks[b].fc1, m.blocks[b].fc2))


def leaves(t):
    return [np.asarray(x, np.float64).ravel() for x in jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_inexact_array))]


def disp(p, p0, j):
    f = node_keys(p, j); a, b = np.concatenate(leaves(f(p))), np.concatenate(leaves(f(p0)))
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def clean_pass(p, enc, tenc, vc, X, masks, want_states=True, bs=200):
    batch = L.make_fns(p, vc.grid)[0] if want_states else None; rows, S = [], []
    for i, (ci, cv, ti, tv) in enumerate(masks):
        Xb = jnp.asarray(V.standardise(X[i * bs:(i + 1) * bs]))
        ctx, Y = A.encode(enc, tenc, Xb, Xb, jnp.asarray(ci), jnp.asarray(cv), jnp.asarray(ti), vc)
        if want_states:
            Pr, pooled, _, _ = batch(ctx, jnp.asarray(ci), jnp.asarray(cv), jnp.asarray(ti), jnp.asarray(tv)); S.append(np.asarray(pooled, np.float32))
        else:
            Pr = A.predict(p, ctx, jnp.asarray(ci), jnp.asarray(cv), jnp.asarray(ti), jnp.asarray(tv))
        rows.append(A.per_image(Pr, Y, tv))
    s = np.concatenate(rows).sum(0)
    return float(s[0] / s[1]), (np.concatenate(S) if want_states else None)


def cka_nodes(Sa, Sb):
    ra = L.residualise(Sa).reshape(-1, *Sa.shape[2:]); rb = L.residualise(Sb).reshape(-1, *Sb.shape[2:])
    return [L.linear_cka(ra[:, j], rb[:, j]) for j in range(1, Sa.shape[2])]   # node 0 (embedding) dropped, as in latent_vit


def main():
    vc, enc, tenc, _ = A.load_encoders(os.path.join(RV, "v0_d6_s0"))
    Xtr, ytr, Xte, yte = D.load_cifar10(root=os.path.join(ROOT, "data"), n_train=-1, n_test=2000, seed=0)
    masks = A.eval_masks(len(Xte), vc, 200)
    if MODE == "disp":
        F = finals(); ref = [x for x in F if x[3] == "bp" and x[4] == 0]; assert ref, "BP seed 0 missing"
        _, pb = load(vc, ref[0][1]); _, Sbp = clean_pass(pb, enc, tenc, vc, Xte, masks)
        res = json.load(open(os.path.join(OUT, f"disp_d{DEPTH}.json"))) if os.path.exists(os.path.join(OUT, f"disp_d{DEPTH}.json")) else {}
        for name, d, wf, arm, seed in F:
            if name in res: continue
            t0 = time.time(); a, p = load(vc, d, wf); p0 = A.make_predictor(vc, a)   # own init: PRNGKey(10000 + seed)
            nm, S = clean_pass(p, enc, tenc, vc, Xte, masks); _, S0 = clean_pass(p0, enc, tenc, vc, Xte, masks)
            rep = json.load(open(d + "/report.json"))["eval"]["clean"]["nmse"] if wf is None else None
            r = {"arm": arm, "seed": seed, "clean_nmse": nm, "report_clean_nmse": rep,
                 "reproduces_report": (abs(nm - rep) / rep <= 1e-4) if rep else None,
                 "disp": [disp(p, p0, j) for j in range(p.n_sub)],
                 "cka_own_init": cka_nodes(S, S0), "cka_bp0": cka_nodes(S, Sbp), "cka_own_init_to_bp0": cka_nodes(S0, Sbp), "reset_delta": []}
            for j in range(p.n_sub):             # reset node j alone to its init, everything else trained
                f = node_keys(p, j); pr = eqx.tree_at(f, p, f(p0))
                r["reset_delta"].append(clean_pass(pr, enc, tenc, vc, Xte, masks, want_states=False)[0] - nm)
            r["sec"] = round(time.time() - t0); res[name] = r; L.dump(res, os.path.join(OUT, f"disp_d{DEPTH}.json"))
            print("DISP", name, round(nm, 4), r["reproduces_report"], r["sec"], flush=True)
    elif MODE == "noise":
        F = finals() + [(os.path.basename(d), d, None, "bp_lr", 0) for d in sorted(glob.glob(f"{SA}/bp_d{DEPTH}_lr*_e25_full_s0"))
                        if "lr3e-3" not in d and os.path.exists(d + "/report.json")]
        res = {}
        for name, d, wf, arm, seed in F:
            a, p = load(vc, d, wf); out = {"arm": arm, "seed": seed, "lr": a.lr}
            per = {}
            for cond, sig in [("clean", 0.0)] + [(f"noise{s_}", s_) for s_ in SIGMAS]:
                r2 = np.random.default_rng(A.EVAL_SEED + 1); rows = []
                for i, (ci, cv, ti, tv) in enumerate(masks):
                    Xb = Xte[i * 200:(i + 1) * 200]
                    Xc = Xb + sig * r2.standard_normal(Xb.shape).astype(np.float32) if sig > 0 else Xb   # same stream as A.corrupt
                    ctx, Y = A.encode(enc, tenc, jnp.asarray(V.standardise(Xc)), jnp.asarray(V.standardise(Xb)), jnp.asarray(ci), jnp.asarray(cv), jnp.asarray(ti), vc)
                    rows.append(A.per_image(A.predict(p, ctx, jnp.asarray(ci), jnp.asarray(cv), jnp.asarray(ti), jnp.asarray(tv)), Y, tv))
                per[cond] = np.concatenate(rows).sum(0)
            ac = per["clean"][2] / per["clean"][3]
            for cond, S in per.items():
                a_ = S[2] / S[3]
                out[cond] = {"nmse": float(S[0] / S[1]), "nmse_cleanalpha": float((S[3] * ac ** 2 - 2 * ac * S[2] + S[1]) / S[1]),
                             "nmse_refit": float((S[3] * a_ ** 2 - 2 * a_ * S[2] + S[1]) / S[1])}
            if wf is None and arm != "bp_matched":
                rep = json.load(open(d + "/report.json"))["eval"]["noise"]["nmse_cal_cleanalpha"]
                out["reproduces_report_sigma0.2"] = abs(out["noise0.2"]["nmse_cleanalpha"] - rep) / rep <= 1e-4
            res[name] = out; print("NOISE", name, {c: round(v["nmse_cleanalpha"], 4) for c, v in out.items() if isinstance(v, dict)}, flush=True)
        res["_zero_predictor"] = "nmse = 1 by definition at every sigma (targets come from the clean image)"
        L.dump(res, os.path.join(OUT, f"noise_d{DEPTH}.json"))
    elif MODE == "epochs":
        target = float(sys.argv[6]); runs = sorted(glob.glob(f"{T1}/bp_d{DEPTH}_lr3e-3_e25_full_s*_ep")); tab, matched = {}, []
        for d in runs:
            if not os.path.exists(d + "/report.json"): continue
            a = cfg_of(d); curve = []
            for f in sorted(glob.glob(d + "/epochs/ep*.eqx")):
                _, p = load(vc, d, f); curve.append((int(os.path.basename(f)[2:4]), clean_pass(p, enc, tenc, vc, Xte, masks, want_states=False)[0]))
            tab[os.path.basename(d)] = curve
            ep, nm = min(curve, key=lambda t: abs(t[1] - target))
            matched.append({"name": f"{os.path.basename(d)}_ep{ep:02d}", "run_dir": d, "path": f"{d}/epochs/ep{ep:02d}.eqx", "seed": a.seed, "epoch": ep, "clean_nmse": nm})
            print("EPOCHS", os.path.basename(d), [round(x[1], 4) for x in curve], "->", ep, flush=True)
        L.dump({"target": target, "matched": matched, "curves": tab}, os.path.join(OUT, f"matched_d{DEPTH}.json"))
    elif MODE == "latent":
        z = np.load(os.path.join(LAT, "target_basis.npz")); U, bands = z["U"], [tuple(x) for x in z["bands"]]
        st = os.path.join(OUT, "states"); os.makedirs(st, exist_ok=True); Xknn, yknn = Xtr[:5000], ytr[:5000]
        for name, d, wf, arm, seed in finals():
            if arm not in ("bp_gn99", "bp_matched"): continue
            f = os.path.join(OUT, f"latent_{name}.json")
            if L.readable(f): continue
            a, p = load(vc, d, wf); t0 = time.time()
            res, per = L.analyse(name, p, enc, tenc, vc, Xte, Xknn, U, bands, os.path.join(st, name + ".npy"))
            Ste, Str, Fk, Fev = res.pop("_probe_inputs"); res["knn_pred"] = V.knn_both(Fk, yknn, Fev, yte[:len(Fev)])
            res.update(arch=ARCH, arm=arm, depth=DEPTH, seed=seed, sec=round(time.time() - t0)); L.dump(res, f)
            print("LATENT", name, round(res["conds"]["clean"]["nmse"], 4), res["sec"], flush=True)
    else:
        raise SystemExit(f"unknown mode {MODE}")
    print("ALL DONE", MODE, flush=True)


if __name__ == "__main__":
    main()
