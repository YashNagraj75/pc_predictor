import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp, equinox as eqx
jax.config.update("jax_default_matmul_precision", "highest")
import data as D, vit_ijepa as V, train_pred_vit as A, train_joint as TJ

# Tier-4 gate for the new gradient path (review CORR 4): on one batch of 8 real images with the real V0 encoders and the
# seed-0 stage-A predictors, the encoder (VJP of the input credit) and predictor gradients of both rules.
#   python gate_joint.py run <root> <dir>      (once on the GPU, once with JAX_PLATFORMS=cpu)
#   python gate_joint.py compare <gpu_dir> <cpu_dir>
# Pass: BP's joint gradient equals jax's gradient of V.loss_fn (cos > 0.9999, norm ratio within 1e-3) on the GPU, and every
# gradient agrees between GPU and CPU to relative 1e-4 (the stage-A gate's threshold); PC's encoder and predictor gradients,
# which add a relaxation and the encoder backward on top, to relative 1e-3 with cosine > 0.9999 (pre-registered 2026-12-16).
def run(root, out, depth=10):
    RV = os.path.join(root, "Q1-PhaseA/runs_vit"); vc, enc, tenc, _ = A.load_encoders(os.path.join(RV, "v0_d6_s0"))
    Xtr = D.load_cifar10(root=os.path.join(root, "data"), n_train=-1, n_test=-1, seed=0)[0]
    rng = np.random.default_rng(0); B = 8; imgs = jnp.asarray(V.standardise(Xtr[:B]))
    cidx, cvalid, tidx, tvalid = (jnp.asarray(x) for x in V.sample_masks(rng, B, vc))
    fl = lambda t: np.asarray(jnp.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_inexact_array))]), np.float64)
    res = {}
    for arm in ("bp", "pc"):
        c = TJ.JCfg(arm=arm, chunk=B, batch=B); st = TJ.START[arm]; src = os.path.join(RV, "stageA", TJ.SRC[st].format(d=depth, s=0))
        sa = json.load(open(src + "/report.json"))["cfg"]; acfg = A.ACfg(**{k: v for k, v in sa.items() if k in A.ACfg.__dataclass_fields__})
        pred = eqx.tree_deserialise_leaves(src + "/predictor.eqx", A.make_predictor(vc, acfg))
        ctx, vjp = eqx.filter_vjp(lambda e: TJ.ctx_of(e, imgs, cidx, cvalid, vc), enc); Y = V.targets_of(tenc, imgs, tidx, vc)
        gp, gx, _ = TJ.rule_grads(c, pred, ctx, cidx, cvalid, tidx, tvalid, Y, TJ.RULE[arm]); (ge,) = vjp(gx)
        res[f"{arm}_enc"], res[f"{arm}_pred"] = fl(ge), fl(gp)
        if arm == "bp":
            ref = eqx.filter_grad(V.loss_fn)((enc, pred), tenc, imgs, cidx, cvalid, tidx, tvalid, vc)
            res["ref_enc"], res["ref_pred"] = fl(ref[0]), fl(ref[1])
    os.makedirs(out, exist_ok=True); np.savez(os.path.join(out, "grads.npz"), **res); print("GATE_JOINT run done", jax.devices()[0].platform, flush=True)


def compare(g, c):
    G, C = np.load(os.path.join(g, "grads.npz")), np.load(os.path.join(c, "grads.npz")); bad = []
    for k in ("enc", "pred"):
        a, b = G[f"bp_{k}"], G[f"ref_{k}"]; cos = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)); r = float(np.linalg.norm(a) / np.linalg.norm(b))
        print(f"BP {k} vs grad(loss_fn): cos {cos:.7f} ratio {r:.7f}"); bad += [] if cos > 0.9999 and abs(r - 1) < 1e-3 else [f"bp_{k} vs loss_fn"]
    for k in G.files:
        rel = float(np.linalg.norm(G[k] - C[k]) / max(np.linalg.norm(C[k]), 1e-30)); cs = float(G[k] @ C[k] / np.linalg.norm(G[k]) / np.linalg.norm(C[k]))
        tl = 1e-3 if k.startswith("pc_") else 1e-4      # pre-registered (user 2026-12-16): PC's two gradients 1e-3 and cos > 0.9999
        print(f"{k}: GPU vs CPU rel {rel:.2e} cos {cs:.7f} (bound {tl:g})")
        bad += [] if rel < tl and (cs > 0.9999 or not k.startswith("pc_")) else [f"{k} GPU vs CPU {rel:.1e}"]
    print("GATE_JOINT", "PASS" if not bad else f"FAIL {bad}"); return not bad


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 10)
    else:
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
