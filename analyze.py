"""Collect the run files into the tables used in the paper: python analyze.py <results dir>"""
import glob, json, re, sys
import numpy as np
from scipy.stats import wilcoxon
R = sys.argv[1]; load = lambda p: json.load(open(p))
def runs(kind, R=R):
    out = {}
    for f in sorted(glob.glob(f"{R}/{kind}_*.json")):
        m = re.match(rf".*/{kind}_(.+)_(\d+)\.json", f); out.setdefault(m[1], {})[int(m[2])] = load(f)
    return out
def table(rs, keys, part="test"):
    for m, s in rs.items():
        if part not in next(iter(s.values())): continue
        v = {k: [np.mean([h[k] for h in d[part]]) for d in s.values()] for k in keys}
        i = [d["info"] for d in s.values()]
        print(f"{m:22s} n={len(s)} " + " ".join(f"{k}={np.mean(x):.3f}±{np.std(x, ddof=1) if len(x) > 1 else 0:.3f}" for k, x in v.items()),
              "| rounds", [q["rounds"] for q in i], "conv", [q["converged"] for q in i], "MB/round", round(i[0]["mb_round_home"], 3),
              "MB to conv", round(np.mean([q["mb_total_home"] for q in i]), 1), "eps", [None if q["epsilon"] is None else float(f"{q['epsilon']:.4g}") for q in i])
def by_home(rs, a, b, k, part="test"):
    """Mean over seeds for each home, then a paired test across homes."""
    g = lambda m: np.mean([[h[k] for h in d[part]] for d in rs[m].values()], 0); x, y = g(a), g(b)
    print(f"{a} vs {b} {k}: {x.mean():.3f} vs {y.mean():.3f}, change {100 * (x.mean() / y.mean() - 1):+.1f}%, better in {(x < y).sum()}/{len(x)} homes, p={wilcoxon(x, y).pvalue if (x != y).any() else 1:.3f}")
fc, rl, d = runs("fc"), runs("rl", f"{R}/base"), load(f"{R}/data.json")
K = ["mae", "rmse", "r2", "wape", "acc10"]
print("persistence", {k: round(np.mean([h[k] for h in d["persistence"]]), 3) for k in K}); table(fc, K)
print("--- unseen REDD homes; persistence", {k: round(np.mean([h[k] for h in d["persistence_new"]]), 3) for k in K}); table(fc, K, "new_homes")
for m in fc:
    if m != "eafa" and len(fc[m]) > 0: by_home(fc, "eafa", m, "rmse")
print("first update norms", np.round(fc["eafa"][0]["info"]["first_update_norm"], 2))
for m in ("eafa", "local", "pooled"): print(m, [(h["home"], round(np.mean([s["test"][i]["mae"] for s in fc[m].values()])), round(np.mean([s["test"][i]["rmse"] for s in fc[m].values()])), round(np.mean([s["test"][i]["r2"] for s in fc[m].values()]), 2), round(np.mean([s["test"][i]["acc10"] for s in fc[m].values()]), 1)) for i, h in enumerate(fc[m][0]["test"])])
if rl:
    K = ["cost", "peak", "disc", "viol", "energy"]; print("=== scheduling")
    for f in sorted(glob.glob(f"{R}/base/fixed_*.json")): x = load(f); rl[f.split("fixed_")[1][:-5]] = {0: dict(x, info=dict(rounds=0, converged=0, mb_round_home=0, mb_total_home=0, epsilon=None))}
    table(rl, K)
    for m, s in rl.items(): print(m, "street peak", round(np.mean([x["street"]["peak"] for x in s.values()]), 3), "sum of peaks", round(np.mean([x["street"]["sum_of_peaks"] for x in s.values()]), 3), s[0]["street"]["days"], s[0]["street"]["homes"])
    for m in rl:
        if m != "eafa": by_home(rl, "eafa", m, "cost"); by_home(rl, "eafa", m, "peak")
print("=== other cases (3 seeds)")
for v in ("base", "leaky", "tight", "mild", "late", "nopeak"):
    q = {f.split("fixed_")[1][:-5]: [load(f)] for f in sorted(glob.glob(f"{R}/{v}/fixed_*.json"))}
    q["fdll"] = [load(f) for f in sorted(glob.glob(f"{R}/{v}/rl_eafa_[0-9].json"))]
    g = {n: (np.mean([[h["cost"] for h in x["test"]] for x in xs]), np.mean([x["street"]["peak"] for x in xs])) for n, xs in q.items() if xs}
    print(v, {n: (f"cost {100 * (c / g['no_control'][0] - 1):+.1f}%", f"street peak {100 * (p / g['no_control'][1] - 1):+.1f}%") for n, (c, p) in g.items() if n != "no_control"})
print("=== short records, RMSE in W")
for f in sorted({re.sub(r"_\d+\.json$", "", f) for f in glob.glob(f"{R}/short/fc_*.json")}):
    x = [np.mean([h["rmse"] for h in load(g)["test"]]) for g in glob.glob(f + "_[0-9].json")]; print(f.split("/fc_")[1], f"{np.mean(x):.0f}±{np.std(x, ddof=1):.0f}")
