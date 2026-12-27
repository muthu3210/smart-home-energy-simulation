"""Driver: python main.py <hourly dir> <weather dir> <out dir> <part> <parts>. One JSON per run; finished runs are skipped."""
import json, os, pickle, sys, time
import numpy as np, jax
import data, run as R
ALL = ("D", "L", "tau", "stale"); less = lambda x: tuple(q for q in ALL if q != x)
METHODS = dict(eafa=dict(use=ALL), fedavg=dict(use=("D",)), fedprox=dict(use=("D",), mu=.01), local=dict(use=None), pooled=dict(use="central"),
               eafa_no_size=dict(use=less("D")), eafa_no_loss=dict(use=less("L")), eafa_no_delay=dict(use=less("tau")), eafa_no_stale=dict(use=less("stale")),
               eafa_top10=dict(use=ALL, keep=.1),
               **{f"eafa_clip_s{s}": dict(use=ALL, C=1.0, sigma=s) for s in (0, .001, .003, .01, .03, .1, 1.2)})
SEEDS = dict(fc=3, rl=5)
def main(hourly, wx, out, part, parts):
    os.makedirs(out, exist_ok=True); homes = data.load_all(hourly, wx, min_days=1)
    H = R.prepare({k: v for k, v in homes.items() if not k.startswith("REDD")})
    new = R.prepare({k: v for k, v in homes.items() if k.startswith("REDD") and len(v["load"]) >= 240})
    for h in new: h["te"] = h["i"] >= h["a"] * 0 + int(h["n"] / 48) * 24          # second half; scale comes from the first 70%
    if part == 0:
        json.dump(dict(homes=[dict(home=h["name"], days=h["n"] // 24, train=int(h["tr"].sum()), val=int(h["va"].sum()), test=int(h["te"].sum()),
                                   mean_kw=float(h["L"].mean()), span=[homes[h["name"]][q] for q in ("start", "end")]) for h in H + new],
                       persistence=R.persistence(H), persistence_new=R.persistence(new)), open(f"{out}/data.json", "w"))
    def save(name, res): json.dump(res, open(f"{out}/{name}.json", "w"))
    jobs = [("fc", m, s) for s in range(SEEDS["fc"]) for m in METHODS]
    for j, (kind, m, s) in enumerate(jobs):
        f = f"fc_{m}_{s}"
        if j % parts != part or os.path.exists(f"{out}/{f}.json"): continue
        t = time.time(); P, i = R.federate("fc", H, s, 40, patience=8, **METHODS[m])
        pickle.dump(jax.tree.map(np.asarray, P), open(f"{out}/{f}.pkl", "wb"))
        res = dict(info=i, test=R.fc_metrics(P, H, "te"), seconds=time.time() - t)
        if m not in ("local",): res["new_homes"] = R.fc_metrics(jax.tree.map(lambda q: q[:len(new)], P), new, "te")
        save(f, res); print(f, round(time.time() - t), i["rounds"], round(np.mean([x["rmse"] for x in res["test"]])), flush=True)
VARIANTS = dict(  # name: (environment changes, tariff)
    base=({}, None), nopeak=(dict(lam3=0.0), None), leaky=(dict(RC=8.0), None), tight=(dict(RC=32.0), None),
    mild=({}, [.22] * 7 + [.28] * 9 + [.32] * 3 + [.28] * 4 + [.22]), late=({}, [.12] * 6 + [.25] * 11 + [.50] * 3 + [.25] * 3 + [.12]))
def schedulers(hourly, wx, out, part, parts, variant="base", seeds=5):
    import fdll
    env, tariff = VARIANTS[variant]; fdll.ENV.update(env)
    homes = data.load_all(hourly, wx, min_days=1); H = R.prepare({k: v for k, v in homes.items() if not k.startswith("REDD")})
    P = pickle.load(open(f"{out}/fc_eafa_0.pkl", "rb")); D = {q: R.make_days(H, P, q, tariff) for q in ("model", "yesterday", "perfect")}
    fixed = [("no_control", 0), ("tou_rule", 1), ("low_setpoint", 2), ("staggered_rule", 3)] + ([("mpc", "model")] if variant != "nopeak" else []) + ([("mpc_perfect", "perfect")] if variant == "base" else [])
    for j, (n, k) in enumerate(fixed):
        if j % parts != part or os.path.exists(f"{out}/{variant}/fixed_{n}.json"): continue
        os.makedirs(f"{out}/{variant}", exist_ok=True); a, b = R.rl_metrics(k, H, D["model"]); json.dump(dict(test=a, street=b), open(f"{out}/{variant}/fixed_{n}.json", "w"))
        print(variant, n, {q: round(np.mean([x[q] for x in a]), 2) for q in ("cost", "peak", "disc", "viol")}, round(b["peak"], 2), flush=True)
    ms = {**METHODS, "eafa_fc_yesterday": dict(use=ALL), "eafa_fc_perfect": dict(use=ALL)}; [ms.pop(q) for q in ("fedprox", "eafa_clip_s0.001", "eafa_clip_s0.003")]
    if variant != "base": ms = {"eafa": ms["eafa"]}
    for j, (m, s) in enumerate([(m, s) for s in range(seeds) for m in ms]):
        f = f"{variant}/rl_{m}_{s}"
        if j % parts != part or os.path.exists(f"{out}/{f}.json"): continue
        os.makedirs(f"{out}/{variant}", exist_ok=True); t = time.time(); d = D[m.split("fc_")[1] if "fc_" in m else "model"]
        Q, i = R.federate("rl", H, s, 400, days=d, **ms[m]); a, b = R.rl_metrics(Q, H, d)
        json.dump(dict(info=i, test=a, street=b, seconds=time.time() - t), open(f"{out}/{f}.json", "w"))
        print(f, round(time.time() - t), {q: round(np.mean([x[q] for x in a]), 2) for q in ("cost", "peak", "disc", "viol")}, round(b["peak"], 2), flush=True)
def short(hourly, wx, out, part, parts):
    """Forecasting when each home has only a short record (days, incl. validation)."""
    homes = data.load_all(hourly, wx, min_days=1); homes = {k: v for k, v in homes.items() if not k.startswith("REDD")}
    os.makedirs(f"{out}/short", exist_ok=True)
    for j, (d, m, s) in enumerate([(d, m, s) for s in range(3) for d in (14, 28, 56) for m in ("local", "eafa", "fedavg", "pooled")]):
        f = f"{out}/short/fc_{m}_d{d}_{s}.json"
        if j % parts != part or os.path.exists(f): continue
        H = R.prepare(homes, history=d); t = time.time(); P, i = R.federate("fc", H, s, 40, patience=8, **METHODS[m])
        json.dump(dict(info=i, test=R.fc_metrics(P, H, "te"), windows=[int(h["tr"].sum()) for h in H], seconds=time.time() - t), open(f, "w"))
        print(f[18:], round(time.time() - t), i["rounds"], round(np.mean([x["rmse"] for x in json.load(open(f))["test"]])), flush=True)
if __name__ == "__main__":
    a = sys.argv; mode = a[6] if len(a) > 6 else "fc"
    if mode == "rl": schedulers(*a[1:4], int(a[4]), int(a[5]), *(a[7:8]), **(dict(seeds=int(a[8])) if len(a) > 8 else {}))
    else: dict(fc=main, short=short)[mode](*a[1:4], int(a[4]), int(a[5]))
