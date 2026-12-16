import argparse, dataclasses as dc, json, math, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp, equinox as eqx, optax
jax.config.update("jax_default_matmul_precision", "highest")
import data as D, vit_ijepa as V, vit_epc as P, train_pred_vit as A

# Tier 4 (2026-12-16; wiki: Method - Tier-4 joint encoder fine-tune; user choices: start from V0 + each rule's own
# stage-A predictor, 2 seeds per rule, A6000 only).  Question: when the predictor's credit also trains the encoder, as in
# a real I-JEPA world model, does PC's credit to its input train the encoder as well as BP's gradient?
#   Start: the gated V0 context and target encoders; the rule's own trained depth-10 stage-A predictor of the same seed
#   (bp: bp_d10_lr3e-3_e25_full_s<s>; pc: gain-matched ePC epc_alm_blk4_d10_lr3e-3_e25_full_s<s>_T20g12).
#   Step (both rules through vit_epc.grads, so both use the same normalisation): ctx = encoder(context patches);
#   Y = layer-normed EMA-target features; (g_pred, g_ctx) = grads(rule, want_input=True); the encoder gradient is the
#   vector-Jacobian product of the context encoder with g_ctx (for PC: the input credit of the relaxed local energy).
#   Separate AdamW optimisers (encoder / predictor), each with its own global-norm clip; EMA target m: ema0 -> 1 linearly.
#   Same fixed hyper-parameters for both rules (no selection): lr_enc 1e-4, lr_pred 1e-3, 1 warm-up epoch, cosine, 10 epochs.
# Logged every 200 steps: loss, output gain, target-feature collapse watch (std, effective rank), and on a fixed 32-image
# batch the cosine of PC's with BP's gradient for the context features and for the encoder parameters (PC runs).
# End: V0 gate protocol on the new target encoder (kNN raw/centred, linear probe, effective rank, full 10k test), the
# stage-A test suite of the predictor with the new encoders, and with the V0 target encoder as a fixed reference.
@dc.dataclass(frozen=True)
class JCfg:
    rule: str = "bp"             # bp | pc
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
    max_steps: int = 0           # >0: stop early (smoke / timing); schedule unchanged


LOG_EVERY = 200
SRC = {"bp": "bp_d{d}_lr3e-3_e25_full_s{s}", "pc": "epc_alm_blk4_d{d}_lr3e-3_e25_full_s{s}_T20g12"}
ARM = {"bp": "bp", "pc": "epc_alm_blk4"}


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


def make_step(c, vc, opt_e, opt_p):
    @eqx.filter_jit
    def step(enc, pred, tenc, oe, op, imgs, cidx, cvalid, tidx, tvalid, m):
        ctx, vjp = eqx.filter_vjp(lambda e: ctx_of(e, imgs, cidx, cvalid, vc), enc)
        Y = V.targets_of(tenc, imgs, tidx, vc)
        gp, gx, rb = rule_grads(c, pred, ctx, cidx, cvalid, tidx, tvalid, Y, c.rule)
        (ge,) = vjp(gx)
        ue, oe = opt_e.update(ge, oe, eqx.filter(enc, eqx.is_inexact_array)); enc = eqx.apply_updates(enc, ue)
        up, op = opt_p.update(gp, op, eqx.filter(pred, eqx.is_inexact_array)); pred = eqx.apply_updates(pred, up)
        tenc = V.ema_update(tenc, enc, m)
        return enc, pred, tenc, oe, op, (jnp.median(rb) if rb is not None else jnp.float32(0.0))
    return step


@eqx.filter_jit
def enc_credit(c, enc, pred, tenc, imgs, cidx, cvalid, tidx, tvalid, vc):   # PC vs BP: context-feature and encoder-parameter cosines
    ctx, vjp = eqx.filter_vjp(lambda e: ctx_of(e, imgs, cidx, cvalid, vc), enc)
    Y = V.targets_of(tenc, imgs, tidx, vc)
    _, gxb, _ = rule_grads(c, pred, ctx, cidx, cvalid, tidx, tvalid, Y, "bp")
    _, gxp, _ = rule_grads(c, pred, ctx, cidx, cvalid, tidx, tvalid, Y, "pc")
    fl = lambda t: jnp.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_inexact_array))])
    eb, ep = fl(vjp(gxb)[0]), fl(vjp(gxp)[0])
    cos = lambda a, b: jnp.sum(a * b) / (jnp.linalg.norm(a) * jnp.linalg.norm(b) + 1e-30)
    return cos(gxp.ravel(), gxb.ravel()), cos(ep, eb), jnp.linalg.norm(ep) / (jnp.linalg.norm(eb) + 1e-30)


def run(c, out_dir, root):
    os.makedirs(out_dir, exist_ok=True)
    RV = os.path.join(root, "Q1-PhaseA/runs_vit")
    vc, enc0, tenc0, meta = A.load_encoders(os.path.join(RV, "v0_d6_s0"))
    src = os.path.join(RV, "stageA", SRC[c.rule].format(d=c.depth, s=c.seed))
    sa = json.load(open(src + "/report.json"))["cfg"]; acfg = A.ACfg(**{k: v for k, v in sa.items() if k in A.ACfg.__dataclass_fields__})
    assert acfg.arm == ARM[c.rule] and acfg.depth == c.depth and acfg.seed == c.seed and acfg.split == "full", (acfg, c)
    assert c.rule == "bp" or (acfg.T == c.T and acfg.gn_iters == c.gn_iters), "PC settings must match the stage-A predictor"
    pred0 = eqx.tree_deserialise_leaves(src + "/predictor.eqx", A.make_predictor(vc, acfg))
    Xtr, ytr, Xte, yte = D.load_cifar10(root=os.path.join(root, "data"), n_train=-1, n_test=-1, seed=0)   # V0 gate protocol: full test
    _, _, Xev, yev = D.load_cifar10(root=os.path.join(root, "data"), n_train=-1, n_test=2000, seed=0)     # stage-A suite images
    spe = len(Xtr) // c.batch
    opt_e, total = optimiser(c.lr_enc, c, spe); opt_p, _ = optimiser(c.lr_pred, c, spe)
    enc, pred, tenc = enc0, pred0, tenc0
    oe, op = opt_e.init(eqx.filter(enc, eqx.is_inexact_array)), opt_p.init(eqx.filter(pred, eqx.is_inexact_array))
    state, step0, log = (enc, pred, tenc, oe, op), 0, []
    ck, logf = os.path.join(out_dir, "ckpt.eqx"), os.path.join(out_dir, "train_log.json")
    src_ck = ck if os.path.exists(ck) else (ck.replace(".eqx", "_prev.eqx") if os.path.exists(ck.replace(".eqx", "_prev.eqx")) else None)
    if src_ck:
        prev = json.load(open(logf)); same = lambda d: {k: v for k, v in d.items() if k != "max_steps"}
        assert same(prev["cfg"]) == same(dc.asdict(c)), "config changed since the checkpoint"
        state, st = eqx.tree_deserialise_leaves(src_ck, (state, jnp.int32(0)))
        step0 = int(st); log = [r for r in prev["log"] if r["step"] <= step0]; print("RESUME at step", step0, flush=True)
    stepf = make_step(c, vc, opt_e, opt_p)
    stop = c.max_steps if c.max_steps > 0 else total
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    rc = np.random.default_rng([c.seed, 99]); Xcr = jnp.asarray(V.standardise(Xtr[:32])); cr = tuple(jnp.asarray(x) for x in V.sample_masks(rc, 32, vc))
    t0, epoch, perm = time.time(), -1, None
    for it in range(step0, stop):
        if it // spe != epoch:
            epoch = it // spe; perm = np.random.default_rng([c.seed, epoch]).permutation(len(Xtr))
        rng = np.random.default_rng([c.seed, 1, it])
        imgs = jnp.asarray(V.standardise(V.augment(rng, Xtr[perm[(it % spe) * c.batch:(it % spe + 1) * c.batch]])))
        cidx, cvalid, tidx, tvalid = (jnp.asarray(x) for x in V.sample_masks(rng, c.batch, vc))
        m = jnp.float32(c.ema0 + (1.0 - c.ema0) * it / total)
        enc, pred, tenc, oe, op = state
        enc, pred, tenc, oe, op, rmed = stepf(enc, pred, tenc, oe, op, imgs, cidx, cvalid, tidx, tvalid, m)
        state = (enc, pred, tenc, oe, op)
        if (it + 1) % LOG_EVERY == 0 or it == step0 or it + 1 == stop:
            ctx = ctx_of(enc, imgs, cidx, cvalid, vc); Y = V.targets_of(tenc, imgs, tidx, vc)
            loss = float(V.masked_mse(A.predict(pred, ctx, cidx, cvalid, tidx, tvalid), Y, tvalid))
            fs = V.features(tenc, Xte[:512], vc); gs = A.gain_stats(pred, ctx, cidx, cvalid, tidx, tvalid)
            row = {"step": it + 1, "loss": loss, "ema": float(m), "feat_std": float(fs.std(0).mean()), "eff_rank": V.eff_rank(fs),
                   "gain_med": float(gs[1]), "gain_max": float(gs[2]), "rho_used_med": float(rmed), "sec": round(time.time() - t0),
                   "peak_gib": round((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2 ** 30, 2)}
            if c.rule == "pc":
                cx_, ce_, rat = enc_credit(c, enc, pred, tenc, Xcr, *cr, vc)
                row.update({"ctx_cos_bp": float(cx_), "enc_cos_bp": float(ce_), "enc_ratio_bp": float(rat)})
            log.append(row); print(json.dumps(row), flush=True)
            r0 = log[0]["eff_rank"]
            if not np.isfinite(loss) or (it + 1 > 1000 and row["eff_rank"] < max(2.0, 0.2 * r0)):
                V.save_json(os.path.join(out_dir, "diverged.json"), {"step": it + 1, "why": "non-finite loss or collapsed features", "cfg": dc.asdict(c)})
                V.save_json(logf, {"log": log, "cfg": dc.asdict(c), "commit": commit, "diverged": it + 1}); print("DIVERGED", it + 1, flush=True)
                return None
        if (it + 1) % spe == 0 or it + 1 == stop:
            V.save_json(logf, {"log": log, "cfg": dc.asdict(c), "commit": commit}); V.save_ckpt(ck, state, it + 1)
    enc, pred, tenc = state[:3]
    for n, o in (("context_encoder", enc), ("target_encoder", tenc), ("predictor", pred)):
        eqx.tree_serialise_leaves(os.path.join(out_dir, n + ".eqx"), o)
    gate = V.gate_report(tenc, vc, Xtr, ytr, Xte, yte)
    Xknn, yknn = Xtr[:5000], ytr[:5000]
    suite, _ = A.evaluate(pred, enc, tenc, vc, Xev, yev, Xknn, yknn)
    suite_v0t, _ = A.evaluate(pred, enc, tenc0, vc, Xev, yev, Xknn, yknn)    # targets from the fixed V0 target encoder
    V.save_json(os.path.join(out_dir, "report.json"), {"cfg": dc.asdict(c), "commit": commit, "source_predictor": src, "steps": stop,
                                                      "gate": gate, "suite": suite, "suite_v0_targets": suite_v0t, "log": log})
    print("RESULT", json.dumps({"linear": gate["trained"]["linear"], "knn_centred": gate["trained"]["knn_centred"], "clean": suite["clean"]["nmse"]}), flush=True)
    return gate


def baseline(root, out_dir):                     # the starting point, same code: V0 gate + each source predictor's suite
    RV = os.path.join(root, "Q1-PhaseA/runs_vit"); vc, enc, tenc, _ = A.load_encoders(os.path.join(RV, "v0_d6_s0"))
    Xtr, ytr, Xte, yte = D.load_cifar10(root=os.path.join(root, "data"), n_train=-1, n_test=-1, seed=0)
    out = {"gate_v0": V.gate_report(tenc, vc, Xtr, ytr, Xte, yte)}
    os.makedirs(out_dir, exist_ok=True); V.save_json(os.path.join(out_dir, "baseline.json"), out); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for f in dc.fields(JCfg):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    ap.add_argument("--out", required=True); ap.add_argument("--root", required=True); ap.add_argument("--baseline", action="store_true")
    ns = vars(ap.parse_args()); out, root, bl = ns.pop("out"), ns.pop("root"), ns.pop("baseline")
    if bl:
        baseline(root, out); sys.exit(0)
    c = JCfg(**ns); assert c.rule in SRC, c.rule
    sys.exit(0 if run(c, out, root) is not None else 3)
