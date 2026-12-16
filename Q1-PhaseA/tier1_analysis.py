import glob, itertools, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Tier-1 checks for the ICML draft (2026-12-16; design in the wiki, Method - Tier-1 controls).  Inference only.
#   python tier1_analysis.py <root> <mode> <arch vit|resnet> <depth> <outdir>
#   pcdev   PC's deviation from BP at PC's final weights (per group, Adam metric and raw; systematic fraction; 32-image
#           gate against the training logs); writes pcdev_d<depth>.json, pert_d<depth>.candidate.json and, if the gate
#           P0(c) passes, the bp_ou profile pert_d<depth>.json
#   states  clean pass of every model: clean nmse, per-node states (pooled over target tokens), branch CKA to own init
#   cka     CKA of the residual stream and of the cumulative increment h_j - h_0, for the pairs the readings need
#   disp    per node: displacement from own init (split into shrinkage along W0 and the orthogonal part; weight-decay floor),
#           and resets (own init, fresh init, zero branch): change in clean nmse and in the prediction
#   noise   pixel-noise sweep, sigma in {0.05, 0.1, 0.2, 0.4}: clean-fitted and refit (direction-only) errors
#   latent  latent_vit.analyse (sensitivity along real noise, top Jacobian singular value) on the tier-1 models
#   credit  per-node cosine of PC's update with BP's, from the PC training logs (free)
#   report  the pre-registered readings P0-P6 (rules: tier1_verdicts.py) -> tier1_report_d<depth>.json
ROOT, MODE, ARCH, DEPTH, OUT = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), os.path.abspath(sys.argv[5])
os.environ["ARCH"] = ARCH
import numpy as np, jax, jax.numpy as jnp, equinox as eqx
jax.config.update("jax_default_matmul_precision", "highest")
import data as D, vit_ijepa as V, vit_epc as P, train_pred_vit as A, latent_vit as L, tier1_verdicts as TV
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
    for arm, kind in [("bp_gn99", "gn"), ("bp_ou", "ou"), ("bp_ou-tau5", "ou_tau5")]:   # ou_tau5: tau_sys 5 epochs (sensitivity)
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
def group_cos(gp, gb, grp, groups, by_leaf=False):   # per group: cosine of PC's with BP's gradient (flat lists of leaves)
    cosf = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))
    out = {}
    for G in groups:
        ii = [i for i, g in enumerate(grp) if g == G]
        if by_leaf:                              # as the training logs: median over the group's leaves of the per-leaf cosine
            out[G] = float(np.median([cosf(gp[i], gb[i]) if np.linalg.norm(gb[i]) > 1e-12 else 1.0 for i in ii]))
        else:
            out[G] = cosf(np.concatenate([gp[i] for i in ii]), np.concatenate([gb[i] for i in ii]))
    return out


def logged_group_cos(mm, grp, groups):           # per logged row: per-group median of the logged per-leaf cosines
    rows = [r for r in json.load(open(mm["dir"] + "/report.json"))["log"] if "leaf_cos" in r]
    assert all(len(r["leaf_cos"]) == len(grp) for r in rows), "leaf_cos length != leaf_groups length"   # review R22
    return [{G: float(np.median([r["leaf_cos"][i] for i, g in enumerate(grp) if g == G])) for G in groups} for r in rows]


def mode_pcdev(vc, enc, tenc, Xtr):
    """PC's deviation from BP at each PC final (rev 3, design review R1-R3, R10).  8 training batches of 256 images x 4
    blocks (the training batch).  Per group G, the cosine of PC's with BP's gradient in the Adam metric u = g / (sqrt(v) +
    eps), v = mean over the batches of g_pc^2 (PC's optimiser saw PC's gradients), and raw; s_G = tan(arccos c_G), the
    orthogonal ratio the bp_ou control reproduces.  f = batch-to-batch consistency of the Adam-metric deviation (the
    systematic fraction).  Also 8 batches of 32 images (the training logs' credit batch): the per-group cosine as the logs
    compute it, for the gate P0(c) against the late-third logged values and the through-training calibration."""
    out, rng = {}, np.random.default_rng(4242)
    mk = lambda n: [(lambda idx: (lambda imgs, m: (A.encode(enc, tenc, imgs, imgs, m[0], m[1], m[2], vc), m))(
        jnp.asarray(V.standardise(V.augment(rng, Xtr[idx]))), tuple(jnp.asarray(x) for x in V.sample_masks(rng, n, vc))))(
        rng.choice(len(Xtr), n, replace=False)) for _ in range(8)]
    big, small = mk(256), mk(32)
    for mm in models({"pc"}):
        a, p = load(vc, mm); grp = A.leaf_groups(p); groups = sorted({g for g in grp if g is not None})
        k, alpha = A.ARMS[a.arm]; rr = float(k) if a.arm in A.BLOCK else 0.0

        def both(bs):
            GB, GP = [], []
            for (ctx, Y), m in bs:
                gs = A.gain_stats(p, ctx, *m); rho = max(1.0, float(gs[1]) / k)
                GB.append(flat(P.grads(p, ctx, *m, Y, "bp", chunk=min(a.chunk, ctx.shape[0]))[0]))
                GP.append(flat(P.grads(p, ctx, *m, Y, A.method_of(a.arm), rho=jnp.float32(rho), alpha=alpha, T=a.T, chunk=min(a.chunk, ctx.shape[0]),
                                       gn_iters=a.gn_iters, rho_rel=rr)[0]))
            return GB, GP
        GB, GP = both(big)
        v = [np.mean([gp[i] ** 2 for gp in GP], 0) for i in range(len(grp))]                 # PC's own second moment
        U = lambda gl: [x / (np.sqrt(v[i]) + A.ADAM_EPS) if grp[i] is not None else 0 * x for i, x in enumerate(gl)]
        cA = [group_cos(U(gp), U(gb), grp, groups) for gb, gp in zip(GB, GP)]; cR = [group_cos(gp, gb, grp, groups) for gb, gp in zip(GB, GP)]
        tr = [i for i, g in enumerate(grp) if g is not None]; cat = lambda ls: np.concatenate([ls[i] for i in tr])
        cosf = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))
        Dd = [cat(U(gp)) - cat(U(gb)) for gb, gp in zip(GB, GP)]
        res = {"cos_adam_total": [cosf(cat(U(gp)), cat(U(gb))) for gb, gp in zip(GB, GP)], "cos_raw_total": [cosf(cat(gp), cat(gb)) for gb, gp in zip(GB, GP)],
               "consistency_d_adam": float(np.mean([cosf(Dd[i], Dd[j]) for i, j in itertools.combinations(range(8), 2)])),
               "consistency_g_adam": float(np.mean([cosf(cat(U(GB[i])), cat(U(GB[j]))) for i, j in itertools.combinations(range(8), 2)])),
               "c_adam": {G: float(np.median([c[G] for c in cA])) for G in groups}, "c_raw": {G: float(np.median([c[G] for c in cR])) for G in groups}}
        res["s_final"] = {G: TV.tan_arccos(c) for G, c in res["c_adam"].items()}
        SB, SP = both(small); c32 = [group_cos(gp, gb, grp, groups, by_leaf=True) for gb, gp in zip(SB, SP)]
        res["c32_final"] = {G: float(np.median([c[G] for c in c32])) for G in groups}
        lg = logged_group_cos(mm, grp, groups); n3 = max(1, len(lg) // 3)
        res["late_third_range"] = {G: (min(r[G] for r in lg[2 * n3:]), max(r[G] for r in lg[2 * n3:])) for G in groups}
        res["logged_median"] = {G: float(np.median([r[G] for r in lg])) for G in groups}
        res["gate_pass"], res["gate_frac"] = TV.pcdev_gate(res["c32_final"], res["late_third_range"])
        # through-training orthogonal ratio, converted from the 32-image raw statistic to the 256x4 Adam-metric one per group
        res["s_train"] = {G: res["s_final"][G] / max(TV.tan_arccos(res["c32_final"][G]), 1e-6) * TV.tan_arccos(res["logged_median"][G]) for G in groups}
        out[mm["name"]] = res
        print("PCDEV", mm["name"], round(float(np.median(res["cos_adam_total"])), 4), round(res["consistency_d_adam"], 3), "gate", res["gate_pass"], round(res["gate_frac"], 2), flush=True)
    L.dump(out, os.path.join(OUT, f"pcdev_d{DEPTH}.json"))
    # bp_ou profile (pre-registered, rev 3): s_G = median over PC seeds of the final-weight Adam-metric orthogonal ratio, or of
    # the through-training one if they differ by more than CALIB_SWITCH (median over groups); f = systematic fraction;
    # tau_sys = 1 epoch.  The profile is written only if every PC seed passes the pcdev gate P0(c); otherwise bp_ou is not run.
    groups = sorted(next(iter(out.values()))["c_adam"]); med = lambda key: {G: float(np.median([r[key][G] for r in out.values()])) for G in groups}
    scale, which, dif = TV.calibration_choice(med("s_final"), med("s_train"))
    prof = {"scale": scale, "calibrated_to": which, "calib_median_rel_diff": dif, "f_sys": float(np.clip(np.median([r["consistency_d_adam"] for r in out.values()]), 0, 1)),
            "tau_sys_steps": float(50000 // 256), "target_c_adam": {G: 1.0 / math.sqrt(1.0 + scale[G] ** 2) for G in groups},
            "target_cos_adam_total": float(np.median([np.median(r["cos_adam_total"]) for r in out.values()])),
            "gate_pass": all(r["gate_pass"] for r in out.values())}
    L.dump(prof, os.path.join(OUT, f"pert_d{DEPTH}.candidate.json"))
    if prof["gate_pass"]:
        L.dump(prof, os.path.join(OUT, f"pert_d{DEPTH}.json"))
    print("PROFILE", which, "f_sys", round(prof["f_sys"], 3), "gate", prof["gate_pass"], flush=True)


def mode_states(vc, enc, tenc, Xte, masks):
    B = list(clean_batches(enc, tenc, vc, Xte, masks))
    for mm in models():
        f = os.path.join(ST, mm["name"] + ".json")
        if L.readable(f) and os.path.exists(os.path.join(ST, mm["name"] + ".npy")): continue
        t0 = time.time(); a, p = load(vc, mm); p0 = init_of(vc, a); fwd = make_fwd(p, p0)
        S, BT, B0, rows = [], [], [], []
        for i, (ctx, Y, m, tv) in enumerate(B):
            pr, hs, bt, b0 = fwd(ctx, *m); rows.append(A.per_image(pr, Y, tv))
            S.append(np.asarray(hs, np.float32)); BT.append(np.asarray(bt, np.float32)); B0.append(np.asarray(b0, np.float32))
            if i == 0:
                ref = A.predict(p, ctx, *m); mk = jnp.asarray(tv)[..., None]
                instr = float(jnp.max(jnp.abs((ref - pr) * mk)) / jnp.max(jnp.abs(ref * mk)))
        s = np.concatenate(rows).sum(0); nm = float(s[0] / s[1]); S = np.concatenate(S)
        assert np.all(np.isfinite(S)), f"non-finite states for {mm['name']}"
        r = {"kind": mm["kind"], "arm": mm["arm"], "seed": mm["seed"], "clean_nmse": nm, "instr_vs_model_rel": instr, "sec": 0}
        if mm["dir"] is not None and mm["w"].endswith("predictor.eqx") and cfg_of(mm["dir"]).split == "full":   # review ORCH N1
            rep = json.load(open(mm["dir"] + "/report.json"))["eval"]["clean"]["nmse"]; r["report_clean_nmse"] = rep; r["reproduces_report"] = abs(nm - rep) / rep <= 1e-4
        if mm["kind"] != "init":
            r["branch_cka_own_init"] = cka_nodes(np.concatenate(BT), np.concatenate(B0), list(range(p.n_sub)))
        np.save(os.path.join(ST, mm["name"] + ".tmp.npy"), S); os.replace(os.path.join(ST, mm["name"] + ".tmp.npy"), os.path.join(ST, mm["name"] + ".npy"))
        r["sec"] = round(time.time() - t0); L.dump(r, f); print("STATES", mm["name"], round(nm, 4), r.get("reproduces_report"), r["sec"], flush=True)


def stage_of(name):                               # "<rerun>_step0025" / "<rerun>_ep05" -> "step0025" / "ep05"; ladder -> "sched975"
    tail = name.rsplit("_", 1)[-1]
    if tail.startswith(("step", "ep")) and tail != "ep":
        return tail
    return next((t for t in name.split("_") if t.startswith("sched")), None)


def mode_cka():
    """Pairs (rev 3): each model vs its own-seed init; every model and init of seeds 0-2 vs the BP finals of seeds 3 and 4
    (the different-seed references; the init pairs anchor P1's paths at the untrained network); same-seed pairs; PC-PC, all 10
    BP-BP finals, init-init; BP across seeds at the same trajectory stage / ladder length (P6's null).  Never a pair from the
    same trajectory.  Stream h_j and increment h_j - h_0, all nodes.  Pair classes are decided at report time from the kinds."""
    from collections import OrderedDict
    MS = {m["name"]: m for m in models() if os.path.exists(os.path.join(ST, m["name"] + ".npy"))}
    bpf = {m["seed"]: n for n, m in MS.items() if m["kind"] == "bp_final"}; init = {m["seed"]: n for n, m in MS.items() if m["kind"] == "init"}
    refs = [bpf[s] for s in (3, 4) if s in bpf]; assert len(refs) == 2, "BP finals of seeds 3 and 4 are the different-seed references"
    pinned, cache = {}, OrderedDict()            # references and inits stay loaded; the rest least-recently-used, 10 at most

    def R(n):
        if n in pinned: return pinned[n]
        if n in cache: cache.move_to_end(n); return cache[n]
        S = np.load(os.path.join(ST, n + ".npy")).astype(np.float32); X = L.residualise(S).reshape(-1, *S.shape[2:]).astype(np.float32)
        v = (X, X - X[:, :1])
        if n in refs or MS[n]["kind"] == "init": pinned[n] = v
        else:
            cache[n] = v
            if len(cache) > 10: cache.popitem(last=False)
        return v

    def pair(a, b):
        (Xa, Ia), (Xb, Ib) = R(a), R(b); n = Xa.shape[1]
        return {"stream": [L.linear_cka(Xa[:, j], Xb[:, j]) for j in range(1, n)], "incr": [L.linear_cka(Ia[:, j], Ib[:, j]) for j in range(1, n)]}
    P_ = set()
    for n, m in MS.items():
        if m["kind"] != "init": P_.add((n, init[m["seed"]]))
        if m["seed"] in (0, 1, 2) and m["kind"] != "bp_final":
            for r in refs: P_.add((n, r))
        if m["kind"] in ("pc", "spc", "gn", "ou", "ou_tau5", "pcvar") and m["seed"] in bpf: P_.add((n, bpf[m["seed"]]))
    for kind in ("pc", "bp_final", "init"):
        P_ |= set(itertools.combinations(sorted(n for n, m in MS.items() if m["kind"] == kind), 2))
    for kind in ("bp_traj", "bp_ladder"):        # BP across seeds at the same stage
        by = {}
        for n, m in MS.items():
            if m["kind"] == kind and m["seed"] in (0, 1, 2): by.setdefault(stage_of(n), []).append(n)
        for ns in by.values(): P_ |= set(itertools.combinations(sorted(ns), 2))
    f = os.path.join(OUT, f"cka_d{DEPTH}.json"); out = ldjson(f, {}); todo = sorted(p for p in P_ if f"{p[0]}|{p[1]}" not in out and f"{p[1]}|{p[0]}" not in out)
    for i, (a, b) in enumerate(todo):
        out[f"{a}|{b}"] = pair(a, b)
        if i % 200 == 199: L.dump(out, f)
    L.dump(out, f); print("CKA pairs", len(out), "new", len(todo), flush=True)


def wd_floor(a, spe=50000 // 256):               # relative displacement of a matrix with zero gradient under decoupled decay
    total = a.sched_steps if a.sched_steps > 0 else a.epochs * spe; warm = max(1, min(a.warmup_epochs * spe, total // 5))
    import optax
    sch = optax.warmup_cosine_decay_schedule(0.0, a.lr, warm, max(total, warm + 1), a.lr * 1e-3)
    return float(1.0 - np.prod([1.0 - float(sch(t)) * a.wd for t in range(total)]))


def mode_disp(vc, enc, tenc, Xte, masks):
    B = list(clean_batches(enc, tenc, vc, Xte, masks)); f = os.path.join(OUT, f"disp_d{DEPTH}.json"); res = ldjson(f, {})
    for mm in models({"bp_final", "pc", "spc", "pcvar", "gn", "ou", "ou_tau5", "bp_rerun"}):
        if mm["name"] in res or (mm["kind"] == "bp_final" and mm["seed"] > 2): continue
        t0 = time.time(); a, p = load(vc, mm); p0 = init_of(vc, a); pf = init_of(vc, a, seed=1000 + a.seed)   # fresh: another key
        nm, Pref = clean_eval(p, B); r = {"kind": mm["kind"], "arm": mm["arm"], "seed": mm["seed"], "clean_nmse": nm, "wd_floor": wd_floor(a),
                                          "disp": [], "shrink": [], "orth": [], "reset": {"own": [], "fresh": [], "zero": []}}
        for j in range(p.n_sub):
            f_ = node_keys(p, j); lw, lw0 = flat(f_(p)), flat(f_(p0))   # 2-D (weight-decayed) leaves only; gains/biases apart (review N5)
            sh = [np.asarray(x).ndim for x in jax.tree_util.tree_leaves(eqx.filter(f_(p), eqx.is_inexact_array))]
            w = np.concatenate([x for x, d in zip(lw, sh) if d == 2]); w0 = np.concatenate([x for x, d in zip(lw0, sh) if d == 2])
            c = float(w @ w0 / max(w0 @ w0, 1e-30)); n0 = max(np.linalg.norm(w0), 1e-30)
            r["disp"].append(float(np.linalg.norm(w - w0) / n0)); r["shrink"].append(c); r["orth"].append(float(np.linalg.norm(w - c * w0) / n0))
            v1 = np.concatenate([x for x, d in zip(lw, sh) if d != 2] or [np.zeros(1)]); v10 = np.concatenate([x for x, d in zip(lw0, sh) if d != 2] or [np.zeros(1)])
            r.setdefault("disp_1d", []).append(float(np.linalg.norm(v1 - v10) / max(np.linalg.norm(v10), 1e-30)))
            zero = eqx.tree_at(last_layer(p, j), p, jax.tree_util.tree_map(lambda x: jnp.zeros_like(x) if eqx.is_inexact_array(x) else x, last_layer(p, j)(p)))
            for tag, q in (("own", eqx.tree_at(f_, p, f_(p0))), ("fresh", eqx.tree_at(f_, p, f_(pf))), ("zero", zero)):
                nr, Pr = clean_eval(q, B)
                fc = float(sum(np.sum((x - y) ** 2) for x, y in zip(Pr, Pref)) / sum(np.sum(y ** 2) for y in Pref))
                r["reset"][tag].append({"d_nmse": nr - nm, "func_change": fc})
        r["mid_reset"] = {}                      # all middle nodes reset together (review R14), own and fresh init
        for tag, src in (("own", p0), ("fresh", pf)):
            q = p
            for j in MID:
                f_ = node_keys(p, j - 1); q = eqx.tree_at(f_, q, f_(src))
            nr, Pr = clean_eval(q, B)
            r["mid_reset"][tag] = {"d_nmse": nr - nm, "func_change": float(sum(np.sum((x - y) ** 2) for x, y in zip(Pr, Pref)) / sum(np.sum(y ** 2) for y in Pref))}
        r["sec"] = round(time.time() - t0); res[mm["name"]] = r; L.dump(res, f); print("DISP", mm["name"], round(nm, 4), r["sec"], flush=True)


def mode_noise(vc, enc, tenc, Xte, masks):
    res = {}
    for mm in models({"bp_final", "pc", "spc", "bp_lr", "bp_e5val", "bp_ladder", "gn", "ou", "ou_tau5", "bp_rerun"}):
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
        rows = [r for r in log if "leaf_cos" in r]; assert all(len(r["leaf_cos"]) == len(grp) for r in rows)
        thirds = np.array_split(np.arange(len(rows)), 3); per = {}
        for G in sorted({g for g in grp if g is not None}):
            ii = [i for i, g in enumerate(grp) if g == G]
            per[G] = [float(np.median([np.median([rows[t]["leaf_cos"][i] for i in ii]) for t in th])) for th in thirds]
        out[mm["name"]] = {"arm": mm["arm"], "seed": mm["seed"], "node_cos_by_third": per, "cos_bp_median": float(np.median([r["cos_bp"] for r in rows]))}
    L.dump(out, os.path.join(OUT, f"credit_d{DEPTH}.json")); print("CREDIT", len(out), flush=True)


def leaves_num(d, pre=""):                       # every float in a nested eval dict, keyed by path
    out = {}
    for k, v in d.items():
        if isinstance(v, dict): out.update(leaves_num(v, pre + k + "/"))
        elif isinstance(v, (int, float)) and not isinstance(v, bool): out[pre + k] = float(v)
    return out


def mode_report():
    """Pre-registered readings P0-P6 (wiki: Method - Tier-1 controls; rules and constants in tier1_verdicts.py, unit-tested).
    Every number from this script's outputs; a reading whose validity gate failed is marked invalid."""
    MM = {m["name"]: m for m in models()}
    st = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(ST + "/*.json")}
    ck, dp, nz = ldjson(os.path.join(OUT, f"cka_d{DEPTH}.json"), {}), ldjson(os.path.join(OUT, f"disp_d{DEPTH}.json"), {}), ldjson(os.path.join(OUT, f"noise_d{DEPTH}.json"), {})
    pert = ldjson(os.path.join(OUT, f"pert_d{DEPTH}.candidate.json"), {})
    mid = [j - 1 for j in MID]; MG = [f"n{j - 1}" for j in MID]; mmid = lambda v: float(np.mean([v[j] for j in mid]))
    kind = lambda n: MM[n]["kind"] if n in MM else st.get(n, {}).get("kind")
    of = lambda k_, seeds=None: sorted(n for n in st if kind(n) == k_ and (seeds is None or st[n]["seed"] in seeds))
    get = lambda a, b: ck.get(f"{a}|{b}") or ck.get(f"{b}|{a}")
    init = {st[n]["seed"]: n for n in of("init")}; bpf = {st[n]["seed"]: n for n in of("bp_final")}; refs = [bpf.get(3), bpf.get(4)]
    rep = {"middle_nodes": MID, "constants": {k: v for k, v in vars(TV).items() if k.isupper()}}

    # ---------------- P0 validity gates
    P0 = {"a_rerun_reproduces_stageA": {}, "b_report_mismatch": [n for n, r in st.items() if r.get("reproduces_report") is False],
          "b_instr_vs_model_max": max((r["instr_vs_model_rel"] for r in st.values()), default=None),
          "b_noise_mismatch": [k for k, v in nz.items() if isinstance(v, dict) and v.get("reproduces_report_sigma0.2") is False],
          "c_pcdev_gate": pert.get("gate_pass"), "d_ou_calibration": {}}
    for n in of("bp_rerun"):
        s_ = st[n]["seed"]; ref = f"{SA}/bp_d{DEPTH}_lr3e-3_e25_full_s{s_}/report.json"
        if os.path.exists(ref):
            A_, B_ = leaves_num(json.load(open(MM[n]["dir"] + "/report.json"))["eval"]), leaves_num(json.load(open(ref))["eval"])
            P0["a_rerun_reproduces_stageA"][n] = bool(A_ and set(A_) == set(B_) and all(TV.rel_ok(A_[k], B_[k]) for k in A_))
        else:
            P0["a_rerun_reproduces_stageA"][n] = None
    P0["b_pass"] = not P0["b_report_mismatch"] and not P0["b_noise_mismatch"] and (P0["b_instr_vs_model_max"] or 0) <= TV.P0_REPRO_REL
    valid_seeds = [st[n]["seed"] for n, ok in P0["a_rerun_reproduces_stageA"].items() if ok]
    calibrated = []
    for n in of("ou") + of("ou_tau5"):
        lg = [x for x in json.load(open(MM[n]["dir"] + "/report.json"))["log"] if "adam_cos_groups" in x and x["step"] > A.PRECOND_FROM]
        if not lg or not pert:
            P0["d_ou_calibration"][n] = {"pass": False, "why": "no logged rows / no profile"}; continue
        rg = {G: float(np.median([x["adam_cos_groups"][G] for x in lg])) for G in lg[0]["adam_cos_groups"]}
        P0["d_ou_calibration"][n] = {**TV.ou_calibrated(rg, pert["target_c_adam"], float(np.median([x["adam_cos"] for x in lg])),
                                                        pert["target_cos_adam_total"], MG), "realised_mid": {G: rg.get(G) for G in MG}}
        if P0["d_ou_calibration"][n]["pass"] and kind(n) == "ou": calibrated.append(n)
    for n in of("gn"):                            # reported, no gate (its rule is raw cosine 0.99)
        lg = [x for x in json.load(open(MM[n]["dir"] + "/report.json"))["log"] if "adam_cos" in x and x["step"] > 1]
        P0.setdefault("gn_adam_metric", {})[n] = {"adam_cos_median": float(np.median([x["adam_cos"] for x in lg])) if lg else None,
                                                  "noise_cos_median": float(np.median([x["noise_cos"] for x in lg])) if lg else None}
    P0["pc_target_cos_adam_total"] = pert.get("target_cos_adam_total")
    rep["P0"] = P0

    # ---------------- P1 trajectory plane
    def xy(n, j, w):
        if kind(n) == "init": x = 1.0
        else:
            c = get(n, init.get(st[n]["seed"])); x = None if c is None else c[w][j]
        ys = [get(n, r) for r in refs]
        return None if x is None or None in ys or None in refs else (x, float(np.mean([c[w][j] for c in ys])))
    paths = {}
    for s_ in valid_seeds:
        rr = next((n for n in of("bp_rerun") if st[n]["seed"] == s_), None)
        names = [init.get(s_)] + [f"{rr}_step{t:04d}" for t in TRAJ_STEPS] + [f"{rr}_ep{e:02d}" for e in TRAJ_EPOCHS]
        paths[s_] = [n for n in names if n in st]
    P1 = {"valid_paths": sorted(paths), "per_model": {}}
    if len(paths) < 2:
        P1["verdict"] = "invalid (fewer than 2 reproducing BP paths)"
    else:
        def deltas(n, w):
            out, pos = [], []
            for j in mid:
                p0 = xy(n, j, w)
                if p0 is None: out.append(None); pos.append(None); continue
                ds = [TV.path_distance([xy(m, j, w) for m in ps if xy(m, j, w) is not None], *p0) for ps in paths.values()]
                out.append(float(np.median([d for d, _ in ds]))); pos.append(float(np.median([q for _, q in ds])))
            return out, pos
        tol = {w: TV.p1_tolerance(list(zip(*[deltas(n, w)[0] for n in of("bp_ladder")])) or [[]] * len(mid)) for w in ("stream", "incr")}
        P1["tolerance"] = tol
        for n in of("pc") + of("spc") + of("gn") + of("ou") + of("ou_tau5") + of("pcvar"):
            (ds, pos), (di, _) = deltas(n, "stream"), deltas(n, "incr")
            vs, vi = TV.p1_seed(ds, tol["stream"], ARCH), TV.p1_seed(di, tol["incr"], ARCH)
            P1["per_model"][n] = {"kind": kind(n), "seed": st[n]["seed"], "delta_stream": ds, "delta_incr": di, "pos_along_path": pos,
                                  "verdict_stream": vs, "verdict_incr": vi, "verdict": TV.p1_combine(vs, vi)}
        P1["verdict"] = TV.across_seeds(P1["per_model"][n]["verdict"] for n in of("pc"))
        P1["ladder_cka_vs_clean"] = [(st[n]["clean_nmse"], mmid(get(n, refs[0])["stream"]) / 2 + mmid(get(n, refs[1])["stream"]) / 2)
                                     for n in of("bp_ladder") + of("pc") if get(n, refs[0]) and get(n, refs[1])]   # descriptive (R13)
    rep["P1"] = P1

    # ---------------- P2 are the middle layers trained?
    Rj = lambda n: [o["func_change"] / max(f_["func_change"], 1e-30) for o, f_ in zip(dp[n]["reset"]["own"], dp[n]["reset"]["fresh"])]
    RM = lambda n: dp[n]["mid_reset"]["own"]["func_change"] / max(dp[n]["mid_reset"]["fresh"]["func_change"], 1e-30)
    bj = lambda n: st[n]["branch_cka_own_init"]
    sp = [n for n in of("spc") if n in dp]; bps = [bpf[s_] for s_ in (0, 1, 2) if s_ in bpf and bpf[s_] in dp]
    P2 = {"per_model": {}}
    if not sp or len(bps) < 2:
        P2["verdict"] = "undetermined (anchors missing)"
    else:
        s0 = sp[0]
        for n in of("pc") + of("gn") + of("ou") + of("ou_tau5") + of("pcvar"):
            if n not in dp: continue
            t1 = [TV.p2_node_tau(Rj(n)[j], Rj(s0)[j], [Rj(b)[j] for b in bps]) for j in mid]
            t2 = [TV.p2_node_tau(bj(n)[j], bj(s0)[j], [bj(b)[j] for b in bps], higher_is_trained=False) for j in mid]
            t3 = TV.p2_node_tau(RM(n), RM(s0), [RM(b) for b in bps])
            ms = [TV.p2_measure(t1, ARCH), TV.p2_measure(t2, ARCH), TV.p2_measure([t3], ARCH, per_node=False)]
            P2["per_model"][n] = {"kind": kind(n), "seed": st[n]["seed"], "tau_reset": t1, "tau_branch": t2, "tau_mid_reset": t3,
                                  "measures": ms, "verdict": TV.p2_seed(ms)}
        P2["verdict"] = TV.p2_overall(P2["per_model"][n]["verdict"] for n in of("pc") if n in P2["per_model"])
    rep["P2"] = P2

    # ---------------- P3 specificity of the CKA divergence
    cd = lambda n: float(np.mean([mmid(get(n, r)["stream"]) for r in refs])) if all(get(n, r) for r in refs) else None
    cs = lambda n: mmid(get(n, bpf[st[n]["seed"]])["stream"]) if st[n]["seed"] in bpf and get(n, bpf[st[n]["seed"]]) else None
    bb = [mmid(get(a, b)["stream"]) for a, b in itertools.combinations(sorted(bpf.values()), 2) if get(a, b)]
    ref_m, ref_sd = (float(np.mean(bb)), float(np.std(bb, ddof=1))) if len(bb) > 1 else (None, None)
    pcs = of("pc"); P3 = {"bp_cross_seed": {"mean": ref_m, "sd": ref_sd, "pairs": len(bb)}, "pc": {n: {"diff": cd(n), "same": cs(n)} for n in pcs}, "controls": {}}
    for k_, ns in (("gn", of("gn")), ("ou", calibrated), ("ou_uncalibrated", [n for n in of("ou") if n not in calibrated]),
                    ("ou_tau5_sensitivity", [n for n in of("ou_tau5") if P0["d_ou_calibration"].get(n, {}).get("pass")])):
        if not ns or ref_m is None: continue
        prim = TV.p3_rule([cd(n) for n in pcs], [cd(n) for n in ns], ref_m, ref_sd)
        sec = TV.p3_rule([cs(n) for n in pcs], [cs(n) for n in ns], ref_m, ref_sd)
        p1c = TV.across_seeds(P1["per_model"].get(n, {}).get("verdict") for n in ns); p2c = TV.p2_overall(P2["per_model"].get(n, {}).get("verdict", "undetermined") for n in ns)
        P3["controls"][k_] = {"models": {n: {"diff": cd(n), "same": cs(n), "clean": st[n]["clean_nmse"]} for n in ns}, "primary": prim, "secondary": sec,
                              "verdict": TV.p3_verdict(prim, sec, [st[n]["clean_nmse"] for n in ns], [st[n]["clean_nmse"] for n in pcs], p1c, p2c)
                              if k_ != "ou_uncalibrated" else "invalid (P0(d) failed)"}
    P3["dose_response"] = {n: {"arm": st[n]["arm"], "cka_mid_diff": cd(n), "p1_delta_med": float(np.median([d for d in P1["per_model"].get(n, {}).get("delta_stream", []) if d is not None]))
                               if P1["per_model"].get(n) else None} for n in of("pc") + of("pcvar") + of("spc")}   # descriptive (R15)
    rep["P3"] = P3

    # ---------------- P4 noise error at matched clean error
    nk = lambda n: nz.get(n) if isinstance(nz.get(n), dict) else None
    ladd = {}
    for n in of("bp_ladder"):
        if nk(n): ladd.setdefault(stage_of(n), []).append(n)
    grp_p = list(ladd.values()) + [[n for n in of("bp_final") if nk(n)]]
    sec_n = [n for n in of("bp_lr") if nk(n) and "_e25_" in n and "lr1e-2" not in n] + [n for n in of("bp_final", {0}) if nk(n)]
    P4 = {"frontier_groups": {stage_of(g[0]) or "finals": len(g) for g in grp_p if g}, "readings": {}, "controls": {}}
    verd = {}
    for s_ in SIGMAS:
        for met in ("nmse_cleanalpha", "nmse_refit"):
            pt = lambda n: (nz[n]["clean"]["nmse"], nz[n][f"noise{s_}"][met])
            xs, ys, band = TV.frontier([[pt(n) for n in g] for g in grp_p])
            r = {n: TV.resid(xs, ys, *pt(n)) for n in pcs if nk(n)}
            verd[(s_, met)] = TV.p4_rule(list(r.values()), band)
            P4["readings"][f"sigma{s_}_{met}"] = {"band": band, "x_range": [min(xs), max(xs)] if xs else None, "resid": r, "verdict": verd[(s_, met)]}
            for k_, ns in (("gn", of("gn")), ("ou", calibrated)):
                if ns: P4["controls"].setdefault(k_, {})[f"sigma{s_}_{met}"] = TV.p4_rule([TV.resid(xs, ys, *pt(n)) for n in ns if nk(n)], band)
    sp2 = sorted((nz[n]["clean"]["nmse"], n) for n in sec_n)
    v_sec = {}
    for met in ("nmse_cleanalpha", "nmse_refit"):
        xs2 = [c for c, _ in sp2]; ys2 = [nz[n]["noise0.2"][met] for _, n in sp2]
        v_sec[met] = TV.p4_rule([TV.resid(xs2, ys2, nz[n]["clean"]["nmse"], nz[n]["noise0.2"][met]) for n in pcs if nk(n)], P4["readings"][f"sigma0.2_{met}"]["band"])
    P4["secondary_lowlr_sigma0.2"] = v_sec; P4["claim"] = TV.p4_claim(verd, v_sec)
    P4["controls_better_anywhere"] = {k_: any(v == "better" for v in d.values()) for k_, d in P4["controls"].items()}
    rep["P4"] = P4

    # ---------------- P5 learning rate 1e-2
    d1 = os.path.join(T1, f"bp_d{DEPTH}_lr1e-2_e5_val_s0"); v3 = os.path.join(SA, f"bp_d{DEPTH}_lr3e-3_e5_val_s0/report.json")
    if os.path.exists(v3) and (os.path.exists(d1 + "/report.json") or os.path.exists(d1 + "/diverged.json")):
        a3 = json.load(open(v3))["eval"]["clean"]["nmse"]
        rep["P5"] = TV.p5(None, a3, True) if not os.path.exists(d1 + "/report.json") else TV.p5(json.load(open(d1 + "/report.json"))["eval"]["clean"]["nmse"], a3)

    # ---------------- P6 PC seed agreement against BP's agreement at the same distance from init
    xm = lambda n: mmid(get(n, init[st[n]["seed"]])["stream"]) if kind(n) != "init" and get(n, init.get(st[n]["seed"])) else 1.0
    ii_ = [mmid(get(a, b)["stream"]) for a, b in itertools.combinations(sorted(init.values()), 2) if get(a, b)]; N1 = float(np.mean(ii_)) if ii_ else None
    stage_pairs = []
    for k_ in ("bp_traj", "bp_ladder"):
        by = {}
        for n in of(k_, set(valid_seeds) if k_ == "bp_traj" else None): by.setdefault(stage_of(n), []).append(n)
        for ns in by.values():
            stage_pairs += [((xm(a) + xm(b)) / 2, mmid(get(a, b)["stream"])) for a, b in itertools.combinations(sorted(ns), 2) if get(a, b)]
    stage_pairs = sorted(stage_pairs + [(1.0, N1)] if N1 is not None else stage_pairs)
    P6 = {"N1_init_init": N1, "pairs": {}}
    for a, b in itertools.combinations(pcs, 2):
        if not get(a, b) or N1 is None: continue
        xb = (xm(a) + xm(b)) / 2; xs6 = [p[0] for p in stage_pairs]
        n2 = float(np.interp(xb, xs6, [p[1] for p in stage_pairs])) if xs6 and min(xs6) <= xb <= max(xs6) else None
        P6["pairs"][f"{a}|{b}"] = {"x_mean": xb, "N2": n2, **TV.p6_pair(mmid(get(a, b)["stream"]), N1, n2)}
    P6["supporting_pairs"] = [k for k, v in P6["pairs"].items() if v["supports"]]
    rep["P6"] = P6
    L.dump(rep, os.path.join(OUT, f"tier1_report_d{DEPTH}.json")); print("REPORT written", {k: rep[k].get("verdict") for k in ("P1", "P2") if k in rep}, P4.get("claim"), flush=True)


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
