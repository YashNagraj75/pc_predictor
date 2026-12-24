import json, os, sys
# Readings of repair10_prereg.md.   python repair10_summary.py <runs dir> <out.json> [stable <arm> <seed>: exit 0 if stable, 1 if not]
R, out = sys.argv[1:3]
def one(a, s):
    d = f"{R}/{a}_s{s}"; p, dv = d + "/report.json", os.path.exists(d + "/diverged.json")
    if not os.path.exists(p) and not dv: return None
    r = json.load(open(p)) if os.path.exists(p) else None; g = (r or json.load(open(d + "/train_log.json")))["log"]
    x = {"diverged": dv, "high_loss_logs": [l["step"] for l in g if l["step"] > 200 and l["loss"] > 0.35], "max_loss_after_200": max((l["loss"] for l in g if l["step"] > 200), default=None),
         "gain_med_max": max(l["gain_med"] for l in g), "enc_cos_bp_min": min(l["enc_cos_bp"] for l in g), "eff_rank_ctx_min": min(l["eff_rank_ctx"] for l in g)}
    x["unstable"] = bool(dv or x["high_loss_logs"])
    if r:
        s0, s1 = r["feat_mse_ctx_v0_start"], r["feat_mse_ctx_v0_end"]
        x.update(f=(s0 - s1) / s0, start=s0, end=s1, steps=r["steps"], T=r["cfg"]["T"], g=r["cfg"]["gn_iters"], pred_nmse=r["suite_secondary"]["clean"]["nmse"], cka_ctx_v0=r["cka_ctx_v0_end"],
                 linear=[r["probe_context_start"]["linear"], r["probe_context"]["linear"], r["probe_context_v0"]["linear"]])
    return x
if len(sys.argv) > 3:
    x = one(sys.argv[4], sys.argv[5]); sys.exit(1 if x is None or x["unstable"] else 0)
X = {a: {s: one(a, s) for s in (0, 1, 2)} for a in ("bpfpc", "pc")}; o = {"runs": X}
if any(v is None for d in X.values() for v in d.values()): o["reading"] = "incomplete"
else:
    B, P = [list(X[a].values()) for a in ("bpfpc", "pc")]; n = sum(p["unstable"] for p in P)
    if any(b["unstable"] or b["f"] < 0.10 for b in B): o["reading"] = "uninformative: BP does not repair the encoder reliably here"
    elif n: o["reading"] = f"PC's repair is still unstable at 10 steps ({n} of 3 seeds)"
    else:
        D = [p["f"] - b["f"] for p, b in zip(P, B)]; m = sum(D) / 3; tol = max(0.05, max(b["f"] for b in B) - min(b["f"] for b in B)); o.update(delta_per_seed=D, mean_delta=m, tol=tol)
        o["reading"] = "PC does not repair the encoder on every seed" if any(p["f"] <= 0 for p in P) else \
            "PC repairs the encoder on every seed; no difference from BP larger than BP's own seed spread" if abs(m) <= tol else \
            "PC repairs the encoder on every seed, but less than BP" if m < 0 else "PC repairs the encoder on every seed, and more than BP"
json.dump(o, open(out, "w"), indent=1); print("   REPAIR10", json.dumps(o))
