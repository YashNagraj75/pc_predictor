import glob, itertools, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Tier-1 checks for the ICML draft (2026-12-16; design in the wiki, Method - Tier-1 controls).  Inference only.
#   python tier1_analysis.py <root> <mode> <arch vit|resnet> <depth> <outdir>
#   pcdev   PC's deviation from BP at PC's final weights (per group, batch-to-batch consistency, Adam-metric cosine);
#           writes pcdev_d<depth>.json and the bp_ou perturbation profile pert_d<depth>.json
#   states  clean pass of every model: clean nmse, per-node states (pooled over target tokens), branch CKA to own init
#   cka     CKA of the residual stream and of the cumulative increment h_j - h_0, for the pairs the readings need
#   disp    per node: displacement from own init (split into shrinkage along W0 and the orthogonal part; weight-decay floor),
#           and resets (own init, fresh init, zero branch): change in clean nmse and in the prediction
#   noise   pixel-noise sweep, sigma in {0.05, 0.1, 0.2, 0.4}: clean-fitted and refit (direction-only) errors
#   latent  latent_vit.analyse (sensitivity along real noise, top Jacobian singular value) on the tier-1 models
#   credit  per-node cosine of PC's update with BP's, from the PC training logs (free)
#   report  the pre-registered readings P0-P6 -> tier1_report_d<depth>.json
ROOT, MODE, ARCH, DEPTH, OUT = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), os.path.abspath(sys.argv[5])
os.environ["ARCH"] = ARCH
import numpy as np, jax, jax.numpy as jnp, equinox as eqx
jax.config.update("jax_default_matmul_precision", "highest")
import data as D, vit_ijepa as V, vit_epc as P, train_pred_vit as A, latent_vit as L
SIGMAS = (0.05, 0.1, 0.2, 0.4)
MID = list(range(13, 19)) if ARCH == "vit" else list(range(9, 19))     # pre-registered middle nodes (1-based, as in the paper)
RV = os.path.join(ROOT, "Q1-PhaseA/runs_vit")
SA = os.path.join(RV, "stageA" + ("_rn" if ARCH == "resnet" else ""))
T1 = os.path.join(RV, "tier1" + ("_rn" if ARCH == "resnet" else ""))
LAT = os.path.join(RV, "latent" + ("_rn" if ARCH == "resnet" else ""))
ST = os.path.join(OUT, "states")
TRAJ_STEPS = (25, 50, 100, 150, 200, 300, 400)                       # early trajectory checkpoints analysed (saved every 25)
TRAJ_EPOCHS = (1, 2, 3, 5, 8, 12, 17, 25)
os.makedirs(ST, exist_ok=True)


def cfg_of(d):
    f = os.path.join(d, "report.json") if os.path.exists(os.path.join(d, "report.json")) else os.path.join(d, "train_log.json")
    c = json.load(open(f))["cfg"]; return A.ACfg(**{k: v for k, v in c.items() if k in A.ACfg.__dataclass_fields__})


def done(d):
    return os.path.isdir(d) and os.path.exists(d + "/report.json") and os.path.exists(d + "/predictor.eqx")


def models(kinds=None):
    """Every model the readings use: dicts with name, kind, arm, seed, dir (None for inits) and weights file."""
    M = []
    add = lambda kind, d, w=None, name=None: M.append({"name": name or os.path.basename(d), "kind": kind, "dir": d, "w": w or d + "/predictor.eqx",
                                                       "arm": cfg_of(d).arm, "seed": cfg_of(d).seed})
    for s in range(5):
        d = f"{SA}/bp_d{DEPTH}_lr3e-3_e25_full_s{s}"
        if done(d): add("bp_final", d)
    for arm, kind in [("epc_alm_blk4", "pc"), ("spc_u1", "spc"), ("epc_alm_k4", "pcvar"), ("epc_k4", "pcvar"), ("epc_k16", "pcvar")]:
        for d in sorted(glob.glob(f"{SA}/{arm}_d{DEPTH}_lr*_e25_full_s*_*")):
            if done(d): add(kind, d)
    for d in sorted(glob.glob(f"{SA}/bp_d{DEPTH}_lr*_e25_full_s0")):
        if "lr3e-3" not in d and done(d): add("bp_lr", d)
    for d in sorted(glob.glob(f"{SA}/bp_d{DEPTH}_lr*_e5_val_s0")):
        if done(d): add("bp_e5val", d)
    for d in sorted(glob.glob(f"{T1}/bp_d{DEPTH}_lr3e-3_sched*_s*")):
        if done(d): add("bp_ladder", d)
    for d in sorted(glob.glob(f"{T1}/bp_d{DEPTH}_lr1e-2_e25_full_s0")):
        if done(d): add("bp_lr", d)
    for arm, kind in [("bp_gn99", "gn"), ("bp_ou", "ou")]:
        for d in sorted(glob.glob(f"{T1}/{arm}_d{DEPTH}_lr3e-3_e25_full_s*")):
            if done(d): add(kind, d)
    for d in sorted(glob.glob(f"{T1}/bp_d{DEPTH}_lr3e-3_e25_full_s*_ep")):   # BP's trajectory (also the reproduction gate)
        if not done(d): continue
        add("bp_rerun", d)
        for t in TRAJ_STEPS:
            f = f"{d}/epochs/step{t:04d}.eqx"
            if os.path.exists(f): add("bp_traj", d, f, f"{os.path.basename(d)}_step{t:04d}")
        for e in TRAJ_EPOCHS:
            f = f"{d}/epochs/ep{e:02d}.eqx"
            if os.path.exists(f): add("bp_traj", d, f, f"{os.path.basename(d)}_ep{e:02d}")
    for s in range(5):                           # untrained networks (seed s init is PRNGKey(10000 + s))
        M.append({"name": f"init_d{DEPTH}_s{s}", "kind": "init", "dir": None, "w": None, "arm": "init", "seed": s})
    return [m for m in M if kinds is None or m["kind"] in kinds]


def load(vc, m):
    if m["dir"] is None:
        a = A.ACfg(arm="bp", depth=DEPTH, seed=m["seed"], arch=ARCH); return a, A.make_predictor(vc, a)
    a = cfg_of(m["dir"]); return a, eqx.tree_deserialise_leaves(m["w"], A.make_predictor(vc, a))


def init_of(vc, a, seed=None):
    return A.make_predictor(vc, A.ACfg(arm="bp", depth=DEPTH, seed=a.seed if seed is None else seed, arch=ARCH))


def node_keys(p, j):                             # the parameters of PC node j (transformer: one sublayer; ResNet: one block)
    if hasattr(p, "embed_m"):
        return lambda m: m.blocks[j]
    b = j // 2
    return (lambda m: (m.blocks[b].ln1, m.blocks[b].qkv, m.blocks[b].proj)) if j % 2 == 0 else (lambda m: (m.blocks[b].ln2, m.blocks[b].fc1, m.blocks[b].fc2))


def last_layer(p, j):                            # the branch's output layer: zeroing it makes the branch output exactly 0
    if hasattr(p, "embed_m"):
        return lambda m: m.blocks[j].c2
    return (lambda m: m.blocks[j // 2].proj) if j % 2 == 0 else (lambda m: m.blocks[j // 2].fc2)


def flat(t):
    return [np.asarray(x, np.float64).ravel() for x in jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_inexact_array))]


# ------------------------------------------------------------------ forward pass with branches (states and branch outputs)
def make_fwd(p, p0):
    """One image, one target block: prediction, pooled stream states h_0..h_L, pooled trained branches f_j(h_{j-1}; W) and
    pooled own-init branches f_j(h_{j-1}; W0) evaluated on the TRAINED stream.  Pooling as latent_vit.forward_instr."""
    def one(c, ci, cv, ti, tv):
        w = tv.astype(jnp.float32); nw = jnp.maximum(jnp.sum(w), 1.0)
        if hasattr(p, "embed_m"):
            h = p.embed_m(c, ci, cv, ti, tv); kv = None; pool = lambda x: jnp.sum(x[ti] * w[:, None], 0) / nw
        else:
            kv = jnp.concatenate([cv, tv]); h = p.embed_(c, ci, ti); NC = ci.shape[0]; pool = lambda x: jnp.sum(x[NC:] * w[:, None], 0) / nw
        hs, bt, b0 = [pool(h)], [], []
        for j in range(p.n_sub):
            f1 = p.f(j, h, kv); bt.append(pool(f1)); b0.append(pool(p0.f(j, h, kv))); h = h + p.scale * f1; hs.append(pool(h))
        pr = p.head_at(h, ti) if hasattr(p, "head_at") else p.head(h, ti.shape[0])
        return pr, jnp.stack(hs), jnp.stack(bt), jnp.stack(b0)
    return eqx.filter_jit(jax.vmap(lambda c, ci, cv, ti, tv: jax.vmap(lambda t1, t2: one(c, ci, cv, t1, t2))(ti, tv)))


def clean_batches(enc, tenc, vc, X, masks, bs=200):
    for i, (ci, cv, ti, tv) in enumerate(masks):
        Xb = jnp.asarray(V.standardise(X[i * bs:(i + 1) * bs]))
        ctx, Y = A.encode(enc, tenc, Xb, Xb, jnp.asarray(ci), jnp.asarray(cv), jnp.asarray(ti), vc)
        yield ctx, Y, (jnp.asarray(ci), jnp.asarray(cv), jnp.asarray(ti), jnp.asarray(tv)), tv


def clean_eval(p, batches):                      # clean nmse and the masked predictions (for function-change readouts)
    rows, Ps = [], []
    for ctx, Y, m, tv in batches:
        Pr = A.predict(p, ctx, *m); rows.append(A.per_image(Pr, Y, tv)); Ps.append(np.asarray(Pr * jnp.asarray(tv)[..., None], np.float32))
    s = np.concatenate(rows).sum(0); return float(s[0] / s[1]), Ps


def cka_nodes(Sa, Sb, nodes):
    ra = L.residualise(Sa.astype(np.float32)).reshape(-1, *Sa.shape[2:]); rb = L.residualise(Sb.astype(np.float32)).reshape(-1, *Sb.shape[2:])
    return [L.linear_cka(ra[:, j], rb[:, j]) for j in nodes]


def ldjson(f, default=None):
    r = L.readable(f); return default if r is None else r


# ------------------------------------------------------------------ modes
def mode_pcdev(vc, enc, tenc, Xtr):
    """At each PC final: 8 training batches (256 images x 4 blocks); d = g_pc - g_bp per group; consistency of d across
    batches vs that of g; cosine after a diagonal Adam metric v = mean_b g_bp^2 (the saved PC optimiser state is gone)."""
    out, rng = {}, np.random.default_rng(4242)
    batches = []
    for b in range(8):
        idx = rng.choice(len(Xtr), 256, replace=False); imgs = jnp.asarray(V.standardise(V.augment(rng, Xtr[idx])))
        m = tuple(jnp.asarray(x) for x in V.sample_masks(rng, 256, vc)); ctx, Y = A.encode(enc, tenc, imgs, imgs, *m, vc); batches.append((ctx, m, Y))
    for mm in models({"pc"}):
        a, p = load(vc, mm); grp = A.leaf_groups(p); groups = sorted({g for g in grp if g is not None})
        k, alpha = A.ARMS[a.arm]; rr = float(k) if a.arm in A.BLOCK else 0.0
        GB, GP = [], []
        for ctx, m, Y in batches:
            gs = A.gain_stats(p, ctx, *m); rho = max(1.0, float(gs[1]) / k)
            gb = P.grads(p, ctx, *m, Y, "bp", chunk=a.chunk)[0]
            gp = P.grads(p, ctx, *m, Y, A.method_of(a.arm), rho=jnp.float32(rho), alpha=alpha, T=a.T, chunk=a.chunk, gn_iters=a.gn_iters, rho_rel=rr)[0]
            GB.append(flat(gb)); GP.append(flat(gp))
        tr = [i for i, g in enumerate(grp) if g is not None]
        cat = lambda ls, ii: np.concatenate([ls[i] for i in ii])
        v = np.mean([cat(gb, tr) ** 2 for gb in GB], 0) + 1e-20
        cosf = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))
        res = {"cos_raw": [cosf(cat(gp, tr), cat(gb, tr)) for gb, gp in zip(GB, GP)],
               "cos_adam_metric": [cosf(cat(gp, tr) / np.sqrt(v), cat(gb, tr) / np.sqrt(v)) for gb, gp in zip(GB, GP)], "groups": {}}
        D_ = [cat(gp, tr) - cat(gb, tr) for gb, gp in zip(GB, GP)]
        res["consistency_d"] = float(np.mean([cosf(D_[i], D_[j]) for i, j in itertools.combinations(range(8), 2)]))
        res["consistency_g"] = float(np.mean([cosf(cat(GB[i], tr), cat(GB[j], tr)) for i, j in itertools.combinations(range(8), 2)]))
        for G in groups:
            ii = [i for i, g in enumerate(grp) if g == G]
            res["groups"][G] = {"rel_dev": float(np.median([np.linalg.norm(cat(gp, ii) - cat(gb, ii)) / max(np.linalg.norm(cat(gb, ii)), 1e-30) for gb, gp in zip(GB, GP)])),
                                "cos": float(np.median([cosf(cat(gp, ii), cat(gb, ii)) for gb, gp in zip(GB, GP)]))}
        out[mm["name"]] = res; print("PCDEV", mm["name"], round(float(np.median(res["cos_raw"])), 4), round(float(np.median(res["cos_adam_metric"])), 4), round(res["consistency_d"], 3), flush=True)
    L.dump(out, os.path.join(OUT, f"pcdev_d{DEPTH}.json"))
    # bp_ou profile (pre-registered rule): s_G = median over PC seeds of rel_dev; correlation time tau = max(1, c_d * steps per
    # epoch) where c_d = batch-to-batch consistency of d clipped to [0, 1]; a = exp(-1 / tau)
    groups = sorted(next(iter(out.values()))["groups"])
    scale = {G: float(np.median([r["groups"][G]["rel_dev"] for r in out.values()])) for G in groups}
    cd = float(np.clip(np.median([r["consistency_d"] for r in out.values()]), 0.0, 1.0)); tau = max(1.0, cd * (50000 // 256))
    L.dump({"scale": scale, "a": math.exp(-1.0 / tau), "tau_steps": tau, "consistency_d": cd,
            "target_cos_adam_metric": float(np.median([np.median(r["cos_adam_metric"]) for r in out.values()])),
            "target_cos_raw": float(np.median([np.median(r["cos_raw"]) for r in out.values()]))}, os.path.join(OUT, f"pert_d{DEPTH}.json"))


def mode_states(vc, enc, tenc, Xte, masks):
    B = list(clean_batches(enc, tenc, vc, Xte, masks))
    for mm in models():
        f = os.path.join(ST, mm["name"] + ".json")
        if L.readable(f) and os.path.exists(os.path.join(ST, mm["name"] + ".npy")): continue
        t0 = time.time(); a, p = load(vc, mm); p0 = init_of(vc, a); fwd = make_fwd(p, p0)
        S, BT, B0, rows = [], [], [], []
        for i, (ctx, Y, m, tv) in enumerate(B):
            pr, hs, bt, b0 = fwd(ctx, *m); rows.append(A.per_image(pr, Y, tv))
            S.append(np.asarray(hs, np.float16)); BT.append(np.asarray(bt, np.float32)); B0.append(np.asarray(b0, np.float32))
            if i == 0:
                ref = A.predict(p, ctx, *m); mk = jnp.asarray(tv)[..., None]
                instr = float(jnp.max(jnp.abs((ref - pr) * mk)) / jnp.max(jnp.abs(ref * mk)))
        s = np.concatenate(rows).sum(0); nm = float(s[0] / s[1]); S = np.concatenate(S)
        r = {"kind": mm["kind"], "arm": mm["arm"], "seed": mm["seed"], "clean_nmse": nm, "instr_vs_model_rel": instr, "sec": 0}
        if mm["dir"] is not None and mm["w"].endswith("predictor.eqx"):
            rep = json.load(open(mm["dir"] + "/report.json"))["eval"]["clean"]["nmse"]; r["report_clean_nmse"] = rep; r["reproduces_report"] = abs(nm - rep) / rep <= 1e-4
        if mm["kind"] != "init":
            r["branch_cka_own_init"] = cka_nodes(np.concatenate(BT), np.concatenate(B0), list(range(p.n_sub)))
        np.save(os.path.join(ST, mm["name"] + ".tmp.npy"), S); os.replace(os.path.join(ST, mm["name"] + ".tmp.npy"), os.path.join(ST, mm["name"] + ".npy"))
        r["sec"] = round(time.time() - t0); L.dump(r, f); print("STATES", mm["name"], round(nm, 4), r.get("reproduces_report"), r["sec"], flush=True)


def mode_cka():
    """Pairs: each model vs its own-seed init; each model vs BP finals of seeds 3 and 4 (a different seed from every model
    of seeds 0-2); same-seed pairs (rule differs, init and data identical); PC-PC, BP-BP, init-init across seeds.  Never a
    pair from the same trajectory.  For each: CKA of the stream h_j and of the cumulative increment h_j - h_0, all nodes."""
    MS = {m["name"]: m for m in models() if os.path.exists(os.path.join(ST, m["name"] + ".npy"))}
    cache = {}

    def R(n):                                    # residualised stream and increment, float32, (rows, nodes+1, w)
        if n not in cache:
            S = np.load(os.path.join(ST, n + ".npy")).astype(np.float32); X = L.residualise(S).reshape(-1, *S.shape[2:]).astype(np.float32)
            cache[n] = (X, X - X[:, :1])
            if len(cache) > 40: cache.pop(next(iter(cache)))
        return cache[n]

    def pair(a, b):
        (Xa, Ia), (Xb, Ib) = R(a), R(b); n = Xa.shape[1]
        return {"stream": [L.linear_cka(Xa[:, j], Xb[:, j]) for j in range(1, n)], "incr": [L.linear_cka(Ia[:, j], Ib[:, j]) for j in range(1, n)]}
    bpf = {m["seed"]: n for n, m in MS.items() if m["kind"] == "bp_final"}; init = {m["seed"]: n for n, m in MS.items() if m["kind"] == "init"}
    refs = [bpf[s] for s in (3, 4) if s in bpf]; assert len(refs) == 2, "BP finals of seeds 3 and 4 are the different-seed references"
    P_ = []
    for n, m in MS.items():
        if m["kind"] != "init": P_.append((n, init[m["seed"]], "own_init"))
        if m["kind"] not in ("init",) and m["seed"] in (0, 1, 2):
            for r in refs: P_.append((n, r, "diff_seed_bp"))
        if m["kind"] in ("pc", "spc", "gn", "ou", "pcvar") and m["seed"] in bpf: P_.append((n, bpf[m["seed"]], "same_seed_bp"))
    for kind, cls in (("pc", "pc_pc"), ("bp_final", "bp_bp"), ("init", "init_init")):
        ns = sorted(n for n, m in MS.items() if m["kind"] == kind)
        P_ += [(a, b, cls) for a, b in itertools.combinations(ns, 2)]
    out = ldjson(os.path.join(OUT, f"cka_d{DEPTH}.json"), {})
    for a, b, cls in P_:
        key = f"{a}|{b}"
        if key not in out:
            out[key] = {"class": cls, **pair(a, b)}
    L.dump(out, os.path.join(OUT, f"cka_d{DEPTH}.json")); print("CKA pairs", len(out), flush=True)


def wd_floor(a, spe=50000 // 256):               # relative displacement of a matrix with zero gradient under decoupled decay
    total = a.sched_steps if a.sched_steps > 0 else a.epochs * spe; warm = max(1, min(a.warmup_epochs * spe, total // 5))
    import optax
    sch = optax.warmup_cosine_decay_schedule(0.0, a.lr, warm, max(total, warm + 1), a.lr * 1e-3)
    return float(1.0 - np.prod([1.0 - float(sch(t)) * a.wd for t in range(total)]))


def mode_disp(vc, enc, tenc, Xte, masks):
    B = list(clean_batches(enc, tenc, vc, Xte, masks)); f = os.path.join(OUT, f"disp_d{DEPTH}.json"); res = ldjson(f, {})
    for mm in models({"bp_final", "pc", "spc", "pcvar", "gn", "ou", "bp_rerun"}):
        if mm["name"] in res or (mm["kind"] == "bp_final" and mm["seed"] > 2): continue
        t0 = time.time(); a, p = load(vc, mm); p0 = init_of(vc, a); pf = init_of(vc, a, seed=1000 + a.seed)   # fresh: another key
        nm, Pref = clean_eval(p, B); r = {"kind": mm["kind"], "arm": mm["arm"], "seed": mm["seed"], "clean_nmse": nm, "wd_floor": wd_floor(a),
                                          "disp": [], "shrink": [], "orth": [], "reset": {"own": [], "fresh": [], "zero": []}}
        for j in range(p.n_sub):
            f_ = node_keys(p, j); w, w0 = np.concatenate(flat(f_(p))), np.concatenate(flat(f_(p0)))
            c = float(w @ w0 / max(w0 @ w0, 1e-30)); n0 = max(np.linalg.norm(w0), 1e-30)
            r["disp"].append(float(np.linalg.norm(w - w0) / n0)); r["shrink"].append(c); r["orth"].append(float(np.linalg.norm(w - c * w0) / n0))
            zero = eqx.tree_at(last_layer(p, j), p, jax.tree_util.tree_map(lambda x: jnp.zeros_like(x) if eqx.is_inexact_array(x) else x, last_layer(p, j)(p)))
            for tag, q in (("own", eqx.tree_at(f_, p, f_(p0))), ("fresh", eqx.tree_at(f_, p, f_(pf))), ("zero", zero)):
                nr, Pr = clean_eval(q, B)
                fc = float(sum(np.sum((x - y) ** 2) for x, y in zip(Pr, Pref)) / sum(np.sum(y ** 2) for y in Pref))
                r["reset"][tag].append({"d_nmse": nr - nm, "func_change": fc})
        r["sec"] = round(time.time() - t0); res[mm["name"]] = r; L.dump(res, f); print("DISP", mm["name"], round(nm, 4), r["sec"], flush=True)


def mode_noise(vc, enc, tenc, Xte, masks):
    res = {}
    for mm in models({"bp_final", "pc", "spc", "bp_lr", "bp_e5val", "bp_ladder", "gn", "ou", "bp_rerun"}):
        a, p = load(vc, mm); out = {"kind": mm["kind"], "arm": mm["arm"], "seed": mm["seed"], "lr": a.lr}; per = {}
        for cond, sig in [("clean", 0.0)] + [(f"noise{s_}", s_) for s_ in SIGMAS]:
            r2 = np.random.default_rng(A.EVAL_SEED + 1); rows = []
            for i, (ci, cv, ti, tv) in enumerate(masks):
                Xb = Xte[i * 200:(i + 1) * 200]
                Xc = Xb + sig * r2.standard_normal(Xb.shape).astype(np.float32) if sig > 0 else Xb   # A.corrupt's stream
                ctx, Y = A.encode(enc, tenc, jnp.asarray(V.standardise(Xc)), jnp.asarray(V.standardise(Xb)), jnp.asarray(ci), jnp.asarray(cv), jnp.asarray(ti), vc)
                rows.append(A.per_image(A.predict(p, ctx, jnp.asarray(ci), jnp.asarray(cv), jnp.asarray(ti), jnp.asarray(tv)), Y, tv))
            per[cond] = np.concatenate(rows).sum(0)
        ac = per["clean"][2] / per["clean"][3]
        for cond, S in per.items():
            a_ = S[2] / S[3]
            out[cond] = {"nmse": float(S[0] / S[1]), "nmse_cleanalpha": float((S[3] * ac ** 2 - 2 * ac * S[2] + S[1]) / S[1]),
                         "nmse_refit": float((S[3] * a_ ** 2 - 2 * a_ * S[2] + S[1]) / S[1])}
        if a.split == "full":
            rep = json.load(open(mm["dir"] + "/report.json"))["eval"]["noise"]["nmse_cal_cleanalpha"]
            out["reproduces_report_sigma0.2"] = abs(out["noise0.2"]["nmse_cleanalpha"] - rep) / rep <= 1e-4
        res[mm["name"]] = out; print("NOISE", mm["name"], {c: round(v["nmse_cleanalpha"], 4) for c, v in out.items() if isinstance(v, dict)}, flush=True)
    res["_zero_predictor"] = "nmse = 1 at every sigma by definition (targets come from the clean image)"
    L.dump(res, os.path.join(OUT, f"noise_d{DEPTH}.json"))


def mode_latent(vc, enc, tenc, Xtr, ytr, Xte, yte):
    z = np.load(os.path.join(LAT, "target_basis.npz")); U, bands = z["U"], [tuple(x) for x in z["bands"]]
    ls = os.path.join(OUT, "latent_states"); os.makedirs(ls, exist_ok=True); Xknn, yknn = Xtr[:5000], ytr[:5000]
    for mm in models({"bp_ladder", "gn", "ou"}):
        if mm["kind"] == "bp_ladder" and mm["seed"] != 0: continue   # the ladder's seed 0 carries the sensitivity frontier
        f = os.path.join(OUT, f"latent_{mm['name']}.json")
        if L.readable(f): continue
        a, p = load(vc, mm); t0 = time.time()
        res, per = L.analyse(mm["name"], p, enc, tenc, vc, Xte, Xknn, U, bands, os.path.join(ls, mm["name"] + ".npy"))
        Ste, Str, Fk, Fev = res.pop("_probe_inputs"); res["knn_pred"] = V.knn_both(Fk, yknn, Fev, yte[:len(Fev)])
        res.update(arch=ARCH, arm=mm["arm"], kind=mm["kind"], depth=DEPTH, seed=mm["seed"], sec=round(time.time() - t0)); L.dump(res, f)
        print("LATENT", mm["name"], round(res["conds"]["clean"]["nmse"], 4), res["sec"], flush=True)


def mode_credit(vc):
    out = {}
    for mm in models({"pc", "pcvar", "spc"}):
        a, p = load(vc, mm); grp = A.leaf_groups(p); log = json.load(open(mm["dir"] + "/report.json"))["log"]
        rows = [r for r in log if "leaf_cos" in r]; n3 = max(1, len(rows) // 3)
        per = {}
        for G in sorted({g for g in grp if g is not None}):
            ii = [i for i, g in enumerate(grp) if g == G]
            per[G] = [float(np.median([np.median([r["leaf_cos"][i] for i in ii]) for r in rows[k * n3:(k + 1) * n3]])) for k in range(3)]
        out[mm["name"]] = {"arm": mm["arm"], "seed": mm["seed"], "node_cos_by_third": per, "cos_bp_median": float(np.median([r["cos_bp"] for r in rows]))}
    L.dump(out, os.path.join(OUT, f"credit_d{DEPTH}.json")); print("CREDIT", len(out), flush=True)


def mode_report():
    """Pre-registered readings (wiki: Method - Tier-1 controls).  Middle nodes MID; every number from this script's outputs."""
    st = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(ST + "/*.json")}
    ck, dp, nz = ldjson(os.path.join(OUT, f"cka_d{DEPTH}.json"), {}), ldjson(os.path.join(OUT, f"disp_d{DEPTH}.json"), {}), ldjson(os.path.join(OUT, f"noise_d{DEPTH}.json"), {})
    mid = [j - 1 for j in MID]; mean_mid = lambda v: float(np.mean([v[j] for j in mid]))
    get = lambda a, b: ck.get(f"{a}|{b}") or ck.get(f"{b}|{a}")
    rep = {"middle_nodes": MID}
    # P0 gates
    reruns = {n: r for n, r in st.items() if r["kind"] == "bp_rerun"}
    rep["P0"] = {"bp_rerun_reproduces_stageA": {}, "finals_reproduce_report": all(r.get("reproduces_report", True) for r in st.values()),
                 "noise_reproduces_report": all(v.get("reproduces_report_sigma0.2", True) for k, v in nz.items() if isinstance(v, dict)),
                 "instr_vs_model_max": max(r["instr_vs_model_rel"] for r in st.values())}
    for n, r in reruns.items():
        s = r["seed"]; ref = next((v for k, v in st.items() if v["kind"] == "bp_final" and v["seed"] == s), None)
        rep["P0"]["bp_rerun_reproduces_stageA"][n] = None if ref is None else abs(r["clean_nmse"] - ref["clean_nmse"]) / ref["clean_nmse"] <= 1e-4
    pert = ldjson(os.path.join(OUT, f"pert_d{DEPTH}.json"), {})
    ou_logs = {}
    for n, r in st.items():
        if r["kind"] == "ou":
            m = next(mm for mm in models({"ou"}) if mm["name"] == n); lg = json.load(open(m["dir"] + "/report.json"))["log"]
            ou_logs[n] = float(np.median([x["adam_cos"] for x in lg if "adam_cos" in x]))
    rep["P0"]["ou_adam_cos_median"] = ou_logs; rep["P0"]["pc_adam_metric_cos_target"] = pert.get("target_cos_adam_metric")
    # P1 trajectory plane: x = CKA to own init, y = mean CKA to the two different-seed BP finals; BP curve from its trajectory,
    # ladder and finals (seeds 0-2); vertical distance of each PC seed from the curve at each middle node
    def xy(n):
        own = next((v for k, v in ck.items() if v["class"] == "own_init" and k.startswith(n + "|")), None)
        ds = [v for k, v in ck.items() if v["class"] == "diff_seed_bp" and k.startswith(n + "|")]
        if own is None or len(ds) != 2: return None
        return [(own["stream"][j], float(np.mean([d["stream"][j] for d in ds]))) for j in range(len(own["stream"]))]
    curve_names = [n for n, r in st.items() if r["kind"] in ("bp_traj", "bp_ladder", "bp_rerun") and r["seed"] in (0, 1, 2)]
    P1 = {"per_seed": {}, "curve_models": len(curve_names)}
    for n, r in st.items():
        if r["kind"] not in ("pc", "gn", "ou", "spc"): continue
        pts = xy(n)
        if pts is None: continue
        dist = []
        for j in mid:
            cx = sorted((xy(c)[j] for c in curve_names if xy(c) is not None), key=lambda t: t[0])
            if len(cx) < 3: dist.append(None); continue
            xs, ys = np.array([t[0] for t in cx]), np.array([t[1] for t in cx]); x0, y0 = pts[j]
            dist.append(float(y0 - np.interp(x0, xs, ys)) if xs.min() <= x0 <= xs.max() else None)
        ok = [d for d in dist if d is not None]
        verdict = "on BP's path" if ok and sum(abs(d) <= 0.05 for d in ok) >= math.ceil(0.8 * len(mid)) else \
                  ("off BP's path" if ok and sum(d < -0.05 for d in ok) >= math.ceil(0.8 * len(mid)) else "mixed")
        P1["per_seed"][n] = {"kind": r["kind"], "xy_mid": [pts[j] for j in mid], "dist_to_curve": dist, "verdict": verdict}
    rep["P1"] = P1
    # P2 trained fraction tau_j from the reset ratio R_j = own / fresh (function change), standard PC and BP as anchors
    def Rj(n):
        d = dp.get(n); return None if d is None else [o["func_change"] / max(f_["func_change"], 1e-30) for o, f_ in zip(d["reset"]["own"], d["reset"]["fresh"])]
    sp = [Rj(n) for n, r in dp.items() if r["kind"] == "spc"]; bp = [Rj(n) for n, r in dp.items() if r["kind"] == "bp_final"]
    P2 = {}
    if sp and bp:
        Rs, Rb = np.mean(sp, 0), np.mean(bp, 0)
        for n, r in dp.items():
            if r["kind"] in ("pc", "gn", "ou"):
                tau = [(Rj(n)[j] - Rs[j]) / (Rb[j] - Rs[j]) if abs(Rb[j] - Rs[j]) > 1e-6 else None for j in mid]
                tv = [t for t in tau if t is not None]
                P2[n] = {"kind": r["kind"], "tau_mid": tau, "median": float(np.median(tv)) if tv else None}
    rep["P2"] = P2
    # P3 specificity: same-seed middle-node mean CKA to BP, PC vs controls
    P3 = {}
    for k, v in ck.items():
        if v["class"] == "same_seed_bp":
            a = k.split("|")[0]; P3[a] = {"kind": st[a]["kind"], "seed": st[a]["seed"], "mid_cka_to_same_seed_bp": mean_mid(v["stream"])}
    bpbp = [mean_mid(v["stream"]) for v in ck.values() if v["class"] == "bp_bp"]
    rep["P3"] = {"models": P3, "bp_cross_seed_mid": float(np.mean(bpbp)) if bpbp else None}
    # P4 noise frontier from the annealed BP routes (ladder, low lr, 5-epoch, finals): linear in clean error; band = 2 sd of residuals
    P4 = {}
    ann = [(v["clean"]["nmse"], v) for k, v in nz.items() if isinstance(v, dict) and v.get("kind") in ("bp_ladder", "bp_lr", "bp_final", "bp_e5val")]
    for s_ in SIGMAS:
        for met in ("nmse_cleanalpha", "nmse_refit"):
            if len(ann) < 4: continue
            x = np.array([c for c, _ in ann]); y = np.array([v[f"noise{s_}"][met] for _, v in ann]); co = np.polyfit(x, y, 1); band = 2 * float(np.std(y - np.polyval(co, x)))
            P4[f"sigma{s_}_{met}"] = {"band": band, "x_range": [float(x.min()), float(x.max())],
                                      "models": {k: {"kind": v["kind"], "resid": float(v[f"noise{s_}"][met] - np.polyval(co, v["clean"]["nmse"])),
                                                     "inside_x_range": bool(x.min() <= v["clean"]["nmse"] <= x.max())}
                                                 for k, v in nz.items() if isinstance(v, dict) and v.get("kind") in ("pc", "gn", "ou", "spc")}}
    rep["P4"] = P4
    # P5 learning rate 1e-2 (5-epoch validation run vs the stage-A 3e-3 one)
    v1 = os.path.join(T1, f"bp_d{DEPTH}_lr1e-2_e5_val_s0/report.json"); v3 = os.path.join(SA, f"bp_d{DEPTH}_lr3e-3_e5_val_s0/report.json")
    if os.path.exists(v1) and os.path.exists(v3):
        a1, a3 = json.load(open(v1))["eval"]["clean"]["nmse"], json.load(open(v3))["eval"]["clean"]["nmse"]
        rep["P5"] = {"val_1e-2": a1, "val_3e-3": a3, "binding": a1 < a3 - 0.002}
    # P6 seed agreement: PC-PC vs init-init in the middle nodes
    pcpc = [mean_mid(v["stream"]) for v in ck.values() if v["class"] == "pc_pc"]; ii = [mean_mid(v["stream"]) for v in ck.values() if v["class"] == "init_init"]
    rep["P6"] = {"pc_pc_mid": pcpc, "init_init_mid": ii, "drop_seed_agreement_claim": bool(pcpc and ii and np.mean(ii) >= np.mean(pcpc) - 0.03)}
    L.dump(rep, os.path.join(OUT, f"tier1_report_d{DEPTH}.json")); print("REPORT written", flush=True)


def main():
    if MODE == "cka":
        return mode_cka()
    if MODE == "report":
        return mode_report()
    vc, enc, tenc, _ = A.load_encoders(os.path.join(RV, "v0_d6_s0"))
    if MODE == "credit":
        return mode_credit(vc)
    Xtr, ytr, Xte, yte = D.load_cifar10(root=os.path.join(ROOT, "data"), n_train=-1, n_test=2000, seed=0)
    masks = A.eval_masks(len(Xte), vc, 200)
    {"pcdev": lambda: mode_pcdev(vc, enc, tenc, Xtr), "states": lambda: mode_states(vc, enc, tenc, Xte, masks),
     "disp": lambda: mode_disp(vc, enc, tenc, Xte, masks), "noise": lambda: mode_noise(vc, enc, tenc, Xte, masks),
     "latent": lambda: mode_latent(vc, enc, tenc, Xtr, ytr, Xte, yte)}[MODE]()
    print("ALL DONE", MODE, flush=True)


if __name__ == "__main__":
    main()
