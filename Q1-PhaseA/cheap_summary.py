import json, math, os, sys
# Readings of cheap_prereg.md.   python cheap_summary.py <runs dir> <out.json>
REF = {"nmse": [0.1987, 0.2245, 0.2136], "mean": 0.2123, "sd": 0.0129, "bp": 0.1897, "knn_centred": 0.5505}
LIM, FAIL = 0.2252, 0.25
FMT = "epc_alm_blk4_d10_lr3e-3_e25_full_s{s}_{t}"
if os.environ.get("ARCH") == "resnet":            # amendment 2
    REF = {"nmse": [0.3178, 0.3342, 0.3436], "mean": 0.3319, "sd": 0.0131, "bp": 0.2494, "knn_centred": 0.5440}
    LIM, FAIL, FMT = 0.3450, 0.40, "epc_alm_blk4_d20_lr3e-3_e25_full_s{s}_{t}"
SET = {"A_T10g4": "T10g4", "B_T5g4": "T5g4"}


def seed_row(d, s):
    if os.path.exists(d + "/diverged.json"):
        return {"seed": s, "failed": True, "why": "diverged at step %s" % json.load(open(d + "/diverged.json")).get("step"), "nmse": None}
    if not os.path.exists(d + "/report.json"):
        return None
    r = json.load(open(d + "/report.json")); v = r["eval"]["clean"]["nmse"]; L = [x for x in r["log"] if x["step"] % 200 == 0]
    bad = not math.isfinite(v) or v >= FAIL; co = sorted(x["cos_bp"] for x in L if "cos_bp" in x)
    dt = sorted((b["sec"] - a["sec"]) / (b["step"] - a["step"]) for a, b in zip(L, L[1:]) if b["sec"] > a["sec"])
    return {"seed": s, "failed": bad, "nmse": v, "minus_T20_same_seed": v - REF["nmse"][s], "knn_centred": r["eval"]["knn_pred"]["knn_centred"],
            "collapse_logs": [x["step"] for x in L if x.get("gain_med", 9e9) < 1 or (x["step"] > 400 and x["loss"] > 0.35)],
            "cos_bp_median": co[len(co) // 2] if co else None, "cos_bp_min": co[0] if co else None, "s_per_step": dt[len(dt) // 2] if dt else None}


def reading(rows):
    n = len(rows); nf = sum(r["failed"] for r in rows)
    if n == 0: return "no finished run"
    if n < 3:
        if any(r["failed"] and r["seed"] == 0 for r in rows): return "failed on seed 0; not continued"
        if nf: return f"{nf} of {n} finished seeds failed; incomplete"
        m = sum(r["nmse"] for r in rows) / n
        return f"works on {n} seed(s)" if m <= LIM else f"less accurate on {n} seed(s)"
    if nf >= 2: return "training breaks with this little inference"
    if nf == 1: return "unreliable with this little inference"
    return "no worse than the 20-step runs, within their seed spread" if sum(r["nmse"] for r in rows) / 3 <= LIM else "trains, but less accurate than the 20-step runs"


def main(B, out):
    S = {"reference": REF}
    for k, t in SET.items():
        rows = [r for s in (0, 1, 2) if (r := seed_row(B + "/" + FMT.format(s=s, t=t), s))]
        ok = [r for r in rows if r["nmse"] is not None]; m = sum(r["nmse"] for r in ok) / len(ok) if ok else None
        kn = sum(r["knn_centred"] for r in ok) / len(ok) if ok else None
        S[k] = {"seeds": rows, "mean_nmse": m, "knn_centred_mean": kn, "knn_flag_low": kn is not None and kn < REF["knn_centred"] - 0.02, "reading": reading(rows)}
    json.dump(S, open(out, "w"), indent=1)
    for k in SET: print("READING", k, "|", S[k]["reading"], "| mean nmse", S[k]["mean_nmse"], "|", [(r["seed"], r["nmse"], r.get("s_per_step"), r.get("collapse_logs")) for r in S[k]["seeds"]])
    return S


if __name__ == "__main__":
    main(*sys.argv[1:3])
