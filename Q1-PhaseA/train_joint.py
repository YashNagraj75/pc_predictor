import argparse, dataclasses as dc, json, math, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp, equinox as eqx, optax
jax.config.update("jax_default_matmul_precision", "highest")
import data as D, vit_ijepa as V, vit_epc as P, train_pred_vit as A, latent_vit as LV

# Tier 4, hybrid (2026-12-16; wiki: Method - Tier-4 joint encoder fine-tune; user choices: hybrid, start from V0 + a stage-A
# predictor, A6000).  Question: when the predictor's credit also trains the encoder, as in a real I-JEPA world model, does
# PC's credit to its input keep / improve the encoder as BP's gradient does?  The encoder itself is NOT PC: it is updated by
# backpropagating the predictor's input credit through the encoder (hybrid; the paper must say so).
#   Arms (rev 2 after 3 reviewers):  pc   gain-matched ePC predictor (epc_alm_blk4), encoder from PC's input credit
#                                    bp   BP throughout, from the BP stage-A predictor
#                                    ctrl BP, encoder learning rate 0 (separates the credit from EMA drift and the restart)
#                                    bpfpc BP rule starting from the PC stage-A predictor (separates rule from start point)
#   Start: the gated V0 context and target encoders; the depth-10 stage-A predictor of the same seed (pc and bpfpc:
#   epc_alm_blk4_d10_lr3e-3_e25_full_s<s>_T20g12; bp and ctrl: bp_d10_lr3e-3_e25_full_s<s>).
#   Step (all arms through vit_epc.grads, same normalisation): ctx = context encoder; Y = layer-normed EMA-target features
#   (no gradient); (g_pred, g_ctx) = grads(rule, want_input=True); encoder gradient = VJP of the context encoder with g_ctx.
#   Separate AdamW optimisers (encoder / predictor), each with its own global-norm clip; EMA m: ema0 -> 1 linearly.
#   Fixed hyper-parameters for every arm (no selection): lr_enc 1e-4 (ctrl: 0), lr_pred 1e-3, 1 warm-up epoch, cosine, 10 epochs.
# Logged every 200 steps: loss, output gain, collapse watch, encoder displacement from V0 (context and target), linear CKA of
# target-encoder features with V0's (1000 test images), and on a fixed 32-image batch the cosine of PC's with BP's credit for
# the context features and the encoder parameters (all arms).  End: probes (kNN raw/centred, linear, effective rank) of the
# new target AND context encoders on the full 10k test (references only in the baseline); secondary: the stage-A test suite
# with the new encoders and with V0's target encoder (targets move with the encoder: not a measure of encoder quality).
# REPAIR TEST (2026-12-17, user choices; wiki: Method - Tier-4 repair test): --damage-blocks K re-initialises the last K of
# the context encoder's blocks (fresh init, key 1000 + seed, identical across arms of a seed); --freeze-target 1 keeps the
# intact V0 target encoder as the target throughout.  The primary measure is then the CONTEXT encoder's probe recovery,
# end - start (start = the damaged encoder, probed once before training and cached in start_probe.json).
@dc.dataclass(frozen=True)
class JCfg:
    arm: str = "bp"              # pc | bp | ctrl | bpfpc
    seed: int = 0
    depth: int = 10
    epochs: int = 10
    lr_enc: float = 1e-4
    lr_pred: float = 1e-3
    warmup_epochs: int = 1
    wd: float = 0.04
    clip: float = 1.0
    ema0: float = 0.996
    T: int = 20
    gn_iters: int = 12
    chunk: int = 32
    batch: int = 256
    max_steps: int = 0           # >0: stop early (smoke); schedule unchanged; the end evaluation uses slices
    damage_blocks: int = 0       # REPAIR TEST: re-initialise the last K context-encoder blocks (key 1000 + seed, same for all arms)
    freeze_target: int = 0       # REPAIR TEST: 1 = targets from the intact V0 target encoder throughout (no EMA update)
    log_every: int = 200         # the collapse rule is still read only every LOG_EVERY = 200 steps
    watch_every: int = 0         # >0: keep the whole training state every watch_every steps in <out>/watch (collapse study)


LOG_EVERY = 200
SRC = {"bp": "bp_d{d}_lr3e-3_e25_full_s{s}", "pc": "epc_alm_blk4_d{d}_lr3e-3_e25_full_s{s}_T20g12"}
RULE = {"pc": "pc", "bp": "bp", "ctrl": "bp", "bpfpc": "bp", "pcenc": "bp"}     # rule for the PREDICTOR's weight gradient
ENC_RULE = {"pc": "pc", "bp": "bp", "ctrl": "bp", "bpfpc": "bp", "pcenc": "pc"} # rule for the credit sent to the ENCODER
START = {"pc": "pc", "bp": "bp", "ctrl": "bp", "bpfpc": "pc", "pcenc": "pc"}    # source predictor of each arm
# pcenc (repair-test review S1): PC's input credit trains the encoder, BP trains the predictor, from the PC stage-A predictor:
#   pcenc vs bpfpc isolates the credit sent to the encoder; pc vs pcenc isolates the predictor's own weight rule.
OLD_CFG = {"log_every": 200, "watch_every": 0}   # defaults for checkpoints and reports made before these fields existed
PC_CKPT_EVERY = 50                               # PC-rule arms checkpoint every 50 steps (repair review ORCH S7)
INTACT_LR = 0.1                                  # repair test: the intact encoder parameters learn at 0.1 x lr_enc (review S6)
ARM = {"bp": "bp", "pc": "epc_alm_blk4"}


def source_dir(RV, c, st):                       # stage-A predictor trained with the run's own T and gn_iters; stageA first, then cheap
    n = SRC[st].format(d=c.depth, s=c.seed).replace("_T20g12", f"_T{c.T}g{c.gn_iters}")
    return next((p for p in (os.path.join(RV, k, n) for k in ("stageA", "cheap")) if os.path.exists(p + "/predictor.eqx")), os.path.join(RV, "stageA", n))


def lr_enc_of(c):
    return 0.0 if c.arm == "ctrl" else c.lr_enc


def optimiser(lr, c, spe):
    total = c.epochs * spe; warm = max(1, c.warmup_epochs * spe)
    sch = optax.warmup_cosine_decay_schedule(0.0, lr, warm, total, lr * 1e-3)
    return optax.chain(optax.clip_by_global_norm(c.clip), optax.adamw(sch, weight_decay=c.wd, mask=V.wd_mask)), total


def ctx_of(enc, imgs, cidx, cvalid, vc):
    return jax.vmap(lambda im, a, b: enc(im, a, b, vc.patch))(imgs, cidx, cvalid)


def rule_grads(c, pred, ctx, cidx, cvalid, tidx, tvalid, Y, rule):
    arm = ARM[rule]; k, alpha = A.ARMS[arm]; rr = float(k) if arm in A.BLOCK else 0.0
    out = P.grads(pred, ctx, cidx, cvalid, tidx, tvalid, Y, A.method_of(arm), rho=jnp.float32(1.0), alpha=alpha, T=c.T, chunk=c.chunk,
                  gn_iters=c.gn_iters, rho_rel=rr, want_input=True, return_rho=rr > 0)
    return out[0], out[1], (out[3] if rr > 0 else None)


def lr_scale_tree(enc, K):                       # 1 for the last K (re-initialised) blocks, INTACT_LR elsewhere; all 1 if K = 0
    sc = jax.tree_util.tree_map(lambda x: jnp.float32(1.0 if K == 0 else INTACT_LR), eqx.filter(enc, eqx.is_inexact_array))
    if K > 0:
        sc = eqx.tree_at(lambda e: e.blocks, sc, list(sc.blocks[:-K]) + [jax.tree_util.tree_map(lambda x: jnp.float32(1.0), b) for b in sc.blocks[-K:]])
    return sc


def make_step(c, vc, opt_e, opt_p, scale):
    @eqx.filter_jit
    def step(enc, pred, tenc, oe, op, imgs, cidx, cvalid, tidx, tvalid, m):
        ctx, vjp = eqx.filter_vjp(lambda e: ctx_of(e, imgs, cidx, cvalid, vc), enc)
        Y = jax.lax.stop_gradient(V.targets_of(tenc, imgs, tidx, vc))
        gp, gx, rb = rule_grads(c, pred, ctx, cidx, cvalid, tidx, tvalid, Y, RULE[c.arm])
        if ENC_RULE[c.arm] != RULE[c.arm]:       # pcenc: the encoder gets the other rule's input credit
            _, gx, rb = rule_grads(c, pred, ctx, cidx, cvalid, tidx, tvalid, Y, ENC_RULE[c.arm])
        (ge,) = vjp(gx)
        ue, oe = opt_e.update(ge, oe, eqx.filter(enc, eqx.is_inexact_array))
        ue = jax.tree_util.tree_map(lambda u, k: u * k, ue, scale); enc = eqx.apply_updates(enc, ue)
        up, op = opt_p.update(gp, op, eqx.filter(pred, eqx.is_inexact_array)); pred = eqx.apply_updates(pred, up)
        tenc = V.ema_update(tenc, enc, m)
        return enc, pred, tenc, oe, op, (jnp.median(rb) if rb is not None else jnp.float32(0.0))
    return step


@eqx.filter_jit
def enc_credit(c, enc, pred, tenc, imgs, cidx, cvalid, tidx, tvalid, vc):   # PC vs BP credit at the current weights
    ctx, vjp = eqx.filter_vjp(lambda e: ctx_of(e, imgs, cidx, cvalid, vc), enc)
    Y = V.targets_of(tenc, imgs, tidx, vc)
    _, gxb, _ = rule_grads(c, pred, ctx, cidx, cvalid, tidx, tvalid, Y, "bp")
    _, gxp, _ = rule_grads(c, pred, ctx, cidx, cvalid, tidx, tvalid, Y, "pc")
    fl = lambda t: jnp.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_inexact_array))])
    eb, ep = fl(vjp(gxb)[0]), fl(vjp(gxp)[0])
    cos = lambda a, b: jnp.sum(a * b) / (jnp.linalg.norm(a) * jnp.linalg.norm(b) + 1e-30)
    return cos(gxp.ravel(), gxb.ravel()), cos(ep, eb), jnp.linalg.norm(ep) / (jnp.linalg.norm(eb) + 1e-30)


def flat(t):
    return np.concatenate([np.asarray(x, np.float64).ravel() for x in jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_inexact_array))])


def finite(t):
    return all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_inexact_array)))


def probes(e, vc, Xtr, ytr, Xte, yte):           # the V0 gate's measurements for one encoder (no references)
    import probes as PR
    Ftr, Fte = V.features(e, Xtr, vc), V.features(e, Xte, vc); sd = Fte.std(0)
    return {**V.knn_both(Ftr, ytr, Fte, yte), "linear": PR.class_probe(Ftr, ytr, Fte, yte)["accuracy"], "eff_rank": V.eff_rank(Fte),
            "min_over_median_std": float(sd.min() / np.median(sd)), "finite": bool(np.all(np.isfinite(Fte)))}


def run(c, out_dir, root):
    os.makedirs(out_dir, exist_ok=True)
    RV = os.path.join(root, "Q1-PhaseA/runs_vit")
    vc, enc0, tenc0, meta = A.load_encoders(os.path.join(RV, "v0_d6_s0")); encv0 = enc0
    if c.damage_blocks > 0:                      # repair test: the last K blocks re-initialised
        fresh = V.Encoder(jax.random.PRNGKey(1000 + c.seed), vc); K = c.damage_blocks
        enc0 = eqx.tree_at(lambda e: e.blocks, enc0, list(enc0.blocks[:-K]) + list(fresh.blocks[-K:]))
    st = START[c.arm]; src = source_dir(RV, c, st)
    sa = json.load(open(src + "/report.json"))["cfg"]; acfg = A.ACfg(**{k: v for k, v in sa.items() if k in A.ACfg.__dataclass_fields__})
    assert acfg.arm == ARM[st] and acfg.depth == c.depth and acfg.seed == c.seed and acfg.split == "full", (acfg, c)
    assert st == "bp" or (acfg.T == c.T and acfg.gn_iters == c.gn_iters), "PC settings must match the stage-A predictor"
    pred0 = eqx.tree_deserialise_leaves(src + "/predictor.eqx", A.make_predictor(vc, acfg))
    Xtr, ytr, Xte, yte = D.load_cifar10(root=os.path.join(root, "data"), n_train=-1, n_test=-1, seed=0)   # V0 gate protocol: full test
    _, _, Xev, yev = D.load_cifar10(root=os.path.join(root, "data"), n_train=-1, n_test=2000, seed=0)     # stage-A suite images
    spe = len(Xtr) // c.batch
    opt_e, total = optimiser(lr_enc_of(c), c, spe); opt_p, _ = optimiser(c.lr_pred, c, spe)
    enc, pred, tenc = enc0, pred0, tenc0
    oe, op = opt_e.init(eqx.filter(enc, eqx.is_inexact_array)), opt_p.init(eqx.filter(pred, eqx.is_inexact_array))
    state, step0, log = (enc, pred, tenc, oe, op), 0, []
    ck, logf = os.path.join(out_dir, "ckpt.eqx"), os.path.join(out_dir, "train_log.json")
    ckp = ck.replace(".eqx", "_prev.eqx"); src_ck = ck if os.path.exists(ck) else (ckp if os.path.exists(ckp) else None)
    if src_ck:
        prev = json.load(open(logf)); same = lambda d: {k: v for k, v in {**OLD_CFG, **d}.items() if k not in ("max_steps", "log_every", "watch_every")}
        assert same(prev["cfg"]) == same(dc.asdict(c)), "config changed since the checkpoint"
        state, stp = eqx.tree_deserialise_leaves(src_ck, (state, jnp.int32(0)))
        step0 = int(stp); log = [r for r in prev["log"] if r["step"] <= step0]; print("RESUME at step", step0, flush=True)
    stepf = make_step(c, vc, opt_e, opt_p, lr_scale_tree(enc0, c.damage_blocks))
    stop = c.max_steps if c.max_steps > 0 else total
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    rc = np.random.default_rng([c.seed, 99]); Xcr = jnp.asarray(V.standardise(Xtr[:32])); cr = tuple(jnp.asarray(x) for x in V.sample_masks(rc, 32, vc))
    Fv0 = V.features(tenc0, Xte[:1000], vc); Fc0 = V.features(encv0, Xte[:1000], vc); we0, wt0, wp0 = flat(enc0), flat(tenc0), flat(pred0)
    fmse = lambda e: float(np.mean((V.features(e, Xte[:1000], vc) - Fc0) ** 2) / np.mean((Fc0 - Fc0.mean(0)) ** 2))   # vs V0 context features
    sm = c.max_steps > 0                         # smoke: evaluation on slices only
    Xg, yg, Xt, yt = (Xtr[:5000], ytr[:5000], Xte[:1000], yte[:1000]) if sm else (Xtr, ytr, Xte, yte)
    sp = os.path.join(out_dir, "start_probe.json")
    if c.damage_blocks > 0 and not os.path.exists(sp):   # the damaged context encoder, before any training (cached for resumes)
        al = []                                  # PC-vs-BP credit alignment at the damaged start, 4 fixed batches (review S2)
        for b in range(4):
            rb_ = np.random.default_rng([c.seed, 77, b]); Xb = jnp.asarray(V.standardise(Xtr[32 * (b + 1):32 * (b + 2)]))
            al.append([float(x) for x in enc_credit(c, enc0, pred0, tenc0, Xb, *(jnp.asarray(x) for x in V.sample_masks(rb_, 32, vc)), vc)])
        V.save_json(sp, {"probe_context_start": probes(enc0, vc, Xg, yg, Xt, yt), "probe_context_v0": probes(encv0, vc, Xg, yg, Xt, yt),
                         "feat_mse_ctx_v0_start": fmse(enc0), "align_start": {"ctx_cos_bp": float(np.mean([a[0] for a in al])),
                         "enc_cos_bp": float(np.mean([a[1] for a in al])), "enc_ratio_bp": float(np.mean([a[2] for a in al]))}, "smoke_slices": sm})
    t0, epoch, perm = time.time(), -1, None

    def diverged(it, why):
        V.save_json(os.path.join(out_dir, "diverged.json"), {"step": it, "why": why, "cfg": dc.asdict(c)})
        V.save_json(logf, {"log": log, "cfg": dc.asdict(c), "commit": commit, "diverged": it}); print("DIVERGED", it, why, flush=True)
        return None
    for it in range(step0, stop):
        if it // spe != epoch:
            epoch = it // spe; perm = np.random.default_rng([c.seed, epoch]).permutation(len(Xtr))
        rng = np.random.default_rng([c.seed, 1, it])
        imgs = jnp.asarray(V.standardise(V.augment(rng, Xtr[perm[(it % spe) * c.batch:(it % spe + 1) * c.batch]])))
        cidx, cvalid, tidx, tvalid = (jnp.asarray(x) for x in V.sample_masks(rng, c.batch, vc))
        m = jnp.float32(1.0 if c.freeze_target else c.ema0 + (1.0 - c.ema0) * it / total)
        enc, pred, tenc, oe, op = state
        enc, pred, tenc, oe, op, rmed = stepf(enc, pred, tenc, oe, op, imgs, cidx, cvalid, tidx, tvalid, m)
        state = (enc, pred, tenc, oe, op)
        if c.watch_every and (it + 1) % c.watch_every == 0:
            os.makedirs(os.path.join(out_dir, "watch"), exist_ok=True)
            if finite(state[:3]):
                V.save_ckpt(os.path.join(out_dir, "watch", f"step{it + 1:04d}.eqx"), state, it + 1)
        if (it + 1) % c.log_every == 0 or it == step0 or it + 1 == stop:
            ctx = ctx_of(enc, imgs, cidx, cvalid, vc); Y = V.targets_of(tenc, imgs, tidx, vc)
            loss = float(V.masked_mse(A.predict(pred, ctx, cidx, cvalid, tidx, tvalid), Y, tvalid))
            fs = V.features(tenc, Xte[:1000], vc); fc = V.features(enc, Xte[:1000], vc); gs = A.gain_stats(pred, ctx, cidx, cvalid, tidx, tvalid)
            cx_, ce_, rat = enc_credit(c, enc, pred, tenc, Xcr, *cr, vc)
            row = {"step": it + 1, "loss": loss, "ema": float(m), "feat_std": float(fs[:512].std(0).mean()), "eff_rank": V.eff_rank(fs[:512]),
                   "cka_tenc_v0": LV.linear_cka(fs, Fv0), "cka_ctx_v0": LV.linear_cka(fc, Fc0), "eff_rank_ctx": V.eff_rank(fc[:512]), "disp_enc": float(np.linalg.norm(flat(enc) - we0) / np.linalg.norm(we0)),
                   "disp_tenc": float(np.linalg.norm(flat(tenc) - wt0) / np.linalg.norm(wt0)), "disp_pred": float(np.linalg.norm(flat(pred) - wp0) / np.linalg.norm(wp0)), "gain_med": float(gs[1]), "gain_max": float(gs[2]),
                   "rho_used_med": float(rmed), "ctx_cos_bp": float(cx_), "enc_cos_bp": float(ce_), "enc_ratio_bp": float(rat),
                   "sec": round(time.time() - t0), "peak_gib": round((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30, 2)}
            log.append(row); print(json.dumps(row), flush=True)
            ek = "eff_rank_ctx" if c.freeze_target else "eff_rank"   # frozen target: watch the context encoder (repair review CORR SF1)
            r0 = log[0].get(ek, row[ek])
            if not np.isfinite(loss) or (it + 1 > 1000 and ((it + 1) % LOG_EVERY == 0 or it + 1 == stop) and row[ek] < max(2.0, 0.2 * r0)):
                return diverged(it + 1, "non-finite loss or collapsed features")
        if (it + 1) % spe == 0 or it + 1 == stop or (RULE[c.arm] == "pc" or ENC_RULE[c.arm] == "pc") and (it + 1) % PC_CKPT_EVERY == 0:
            if not finite(state[:3]):            # never checkpoint a non-finite state (review ORCH 2)
                return diverged(it + 1, "non-finite weights")
            V.save_json(logf, {"log": log, "cfg": dc.asdict(c), "commit": commit}); V.save_ckpt(ck, state, it + 1)
    enc, pred, tenc = state[:3]
    for n, o in (("context_encoder", enc), ("target_encoder", tenc), ("predictor", pred)):
        eqx.tree_serialise_leaves(os.path.join(out_dir, n + ".eqx"), o)
    ev = (Xev[:400], yev[:400], Xtr[:1000], ytr[:1000]) if sm else (Xev, yev, Xtr[:5000], ytr[:5000])
    rep = {"cfg": dc.asdict(c), "commit": commit, "source_predictor": src, "steps": stop, "smoke_slices": sm,
           "probe_target": probes(tenc, vc, Xg, yg, Xt, yt), "probe_context": probes(enc, vc, Xg, yg, Xt, yt),
           "cka_tenc_v0_end": LV.linear_cka(V.features(tenc, Xte[:1000], vc), Fv0), "cka_ctx_v0_end": LV.linear_cka(V.features(enc, Xte[:1000], vc), Fc0),
           **(json.load(open(sp)) if c.damage_blocks > 0 else {}), "feat_mse_ctx_v0_end": fmse(enc),
           "suite_intact_ctx_secondary": A.evaluate(pred, encv0, tenc0, vc, *ev)[0],
           "suite_secondary": A.evaluate(pred, enc, tenc, vc, *ev)[0], "suite_v0_targets_secondary": A.evaluate(pred, enc, tenc0, vc, *ev)[0], "log": log}
    V.save_json(os.path.join(out_dir, "report.json"), rep)
    print("RESULT", json.dumps({"linear_t": rep["probe_target"]["linear"], "linear_c": rep["probe_context"]["linear"], "cka_v0": rep["cka_tenc_v0_end"]}), flush=True)
    return rep


def baseline(root, out_dir):                     # V0, same code: full gate (with references) + probes of both encoders
    RV = os.path.join(root, "Q1-PhaseA/runs_vit"); vc, enc, tenc, _ = A.load_encoders(os.path.join(RV, "v0_d6_s0"))
    Xtr, ytr, Xte, yte = D.load_cifar10(root=os.path.join(root, "data"), n_train=-1, n_test=-1, seed=0)
    out = {"gate_v0": V.gate_report(tenc, vc, Xtr, ytr, Xte, yte), "probe_context_v0": probes(enc, vc, Xtr, ytr, Xte, yte)}
    out["probe_target_v0"] = out["gate_v0"]["trained"]
    os.makedirs(out_dir, exist_ok=True); V.save_json(os.path.join(out_dir, "baseline.json"), out); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for f in dc.fields(JCfg):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    ap.add_argument("--out", required=True); ap.add_argument("--root", required=True); ap.add_argument("--baseline", action="store_true")
    ns = vars(ap.parse_args()); out, root, bl = ns.pop("out"), ns.pop("root"), ns.pop("baseline")
    if bl:
        baseline(root, out); sys.exit(0)
    c = JCfg(**ns); assert c.arm in RULE, c.arm
    sys.exit(0 if run(c, out, root) is not None else 3)
