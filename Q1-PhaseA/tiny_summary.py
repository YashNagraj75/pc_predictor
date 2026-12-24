import glob, json, math, os, statistics as S, sys
# Readings of tiny_prereg.md for one inference setting.   python tiny_summary.py <runs dir> <tag, e.g. T10g4> <out.json>
R, T, out = sys.argv[1:]; rep = lambda d: json.load(open(d + "/report.json")) if os.path.exists(d + "/report.json") else None
bp = [rep(d) for d in sorted(glob.glob(f"{R}/bp_s?"))]; bp = [r["eval"]["clean"]["nmse"] for r in bp if r]; m = S.mean(bp)
o = {"tag": T, "bp": bp, "bp_mean": m, "pc": {}}
for s in (0, 1, 2):
    d = f"{R}/pc_{T}_s{s}"; r = rep(d); dv = os.path.exists(d + "/diverged.json")
    if not r and not dv: continue
    g = [x for x in (r or json.load(open(d + "/train_log.json")))["log"] if x["step"] % 200 == 0 and "gain_med" in x]
    v = r["eval"]["clean"]["nmse"] if r else math.inf
    o["pc"][s] = {"nmse": v, "gap": v / m - 1, "failed": bool(dv or (r and r.get("stopped_at", 0)) or not v / m - 1 < 1), "knn_centred": r["eval"]["knn_pred"]["knn_centred"] if r else None,
                  "collapse_logs": [x["step"] for x in g if x["step"] > 400 and (x["gain_med"] < 1 or x["loss"] > 0.35)],
                  "peak_gain": max((x["gain_med"] for x in g), default=None), "median_cos_bp": S.median(x["cos_bp"] for x in g) if g else None}
if len(o["pc"]) == 3 and len(bp) == 3:
    n = sum(x["failed"] for x in o["pc"].values()); gm = S.mean(x["gap"] for x in o["pc"].values()); o["mean_gap"] = gm
    o["reading"] = "feasibility does not carry over to the second dataset" if n >= 2 else "trains on two of three seeds; unreliable on the second dataset" if n == 1 else \
        "feasibility carries over, with a gap similar to CIFAR-10's (+11.9%)" if gm <= 0.20 else "PC trains on the second dataset, with a larger gap"
json.dump(o, open(out, "w"), indent=1); print("   SUMMARY", json.dumps(o)); sys.exit(20 if any(x["collapse_logs"] for x in o["pc"].values()) else 0)
