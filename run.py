"""Federated runs. Every number in the paper's results section must come from the JSON written here."""
import json, sys, time
import jax, jax.numpy as jnp, numpy as np
from jax.flatten_util import ravel_pytree
import fdll as F
from privacy import epsilon

PRICE = np.array([.15] * 7 + [.28] * 9 + [.40] * 3 + [.28] * 4 + [.15], "f4")   # assumed time-of-use tariff per kWh

def prepare(homes, cap_days=365, history=None):
    """Windows, chronological 70/15/15 split and scaling from training data only."""
    out = []
    for name, h in homes.items():
        n = min(len(h["load"]) // 24, cap_days) * 24; L = h["load"][:n]; hr = np.arange(n) % 24
        a, b = int(n / 24 * .7) * 24, int(n / 24 * .85) * 24
        lo = 0
        if history: lo = max(0, b - history * 24); a = b - max((b - lo) // 96, 2) * 24                  # short record: last quarter of it validates
        s = np.percentile(L[lo:a], 99) + 1e-3
        night = np.median(L[lo:a][hr[lo:a] < 5]); occ = ((L > 1.5 * night) & (hr >= 6)).astype("f4")
        occ = np.roll(occ, 1)                                            # proxy known only up to the previous hour
        Z = np.stack([PRICE[hr] * 2, h["tout"][:n] / 30, occ, L / s, h["status"][:n, 0], h["status"][:n, 1],
                      np.sin(hr * np.pi / 12), np.cos(hr * np.pi / 12), h["weekend"][:n]], 1).astype("f4")
        i = np.arange(n - 48 + 1); t = np.asarray(h["t"][:n]); i = i[t[i + 47] - t[i] == 47]       # no window may span a gap
        X = Z[i[:, None] + np.arange(24)]; Y = (L / s)[i[:, None] + np.arange(24, 48)]
        tr, va, te = (i >= lo) & (i + 48 <= a), (i >= a) & (i + 48 <= b), i >= b
        out.append(dict(name=name, s=s, n=n, a=a, b=b, X=X, Y=Y, i=i, tr=tr, va=va, te=te, L=L, occ=occ,
                        tout=h["tout"][:n], defer=h["defer"][:n]))
    return out
def pad(xs):
    m = max(len(x) for x in xs); return jnp.array(np.stack([np.concatenate([x, np.zeros((m - len(x),) + x.shape[1:], x.dtype)]) for x in xs]))

class System:
    """Simulated link delay and lateness of each home, fixed by seed."""
    def __init__(s, N, seed):
        r = np.random.default_rng(1000 + seed); s.r = r
        s.tau = r.uniform(50, 500, N); s.late_p = r.uniform(0, .3, N)
    def late(s): return s.r.random(len(s.late_p)) < s.late_p

predict = jax.jit(jax.vmap(F.forecast))
def fc_metrics(P, H, part):
    r = []
    for i, h in enumerate(H):
        X, y = h["X"][h[part]], h["Y"][h[part]] * h["s"]
        p = np.asarray(jax.jit(F.forecast)(jax.tree.map(lambda q: q[i], P), X)) * h["s"]
        e = p - y
        r.append(dict(home=h["name"], mae=float(abs(e).mean()) * 1e3, rmse=float((e ** 2).mean() ** .5) * 1e3,
                      r2=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), wape=float(abs(e).sum() / y.sum() * 100),
                      acc10=float((abs(e) <= .1 * y).mean() * 100)))
    return r
def persistence(H):
    r = []
    for h in H:
        y = h["Y"][h["te"]] * h["s"]; e = h["X"][h["te"]][:, :, 3] * h["s"] - y
        r.append(dict(home=h["name"], mae=float(abs(e).mean()) * 1e3, rmse=float((e ** 2).mean() ** .5) * 1e3, wape=float(abs(e).sum() / y.sum() * 100),
                      r2=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), acc10=float((abs(e) <= .1 * y).mean() * 100)))
    return r

def federate(kind, H, seed, rounds, use, C=None, sigma=0., keep=1., mu=0., steps=20, patience=10, days=None):
    """kind 'fc' or 'rl'. use=None: local training only; use='central': pooled data."""
    N = len(H); key = jax.random.PRNGKey(seed); sysm = System(N, seed)
    D = jnp.array([float(h["tr"].sum()) for h in H]); k0, key = jax.random.split(key)
    if kind == "fc":
        if use == "central": PX, PY = (jnp.array(np.concatenate([h[q][h["tr"]] for h in H])) for q in "XY")
        g = F.init_forecaster(k0); X, Y = pad([h["X"][h["tr"]] for h in H]), pad([h["Y"][h["tr"]] for h in H]); n = D
        rs = np.random.default_rng(0); vi = [rs.choice(np.flatnonzero(h["va"]), 128, replace=h["va"].sum() < 128) for h in H]
        VX, VY = jnp.stack([h["X"][i] for h, i in zip(H, vi)]), jnp.stack([h["Y"][i] for h, i in zip(H, vi)])
        val = jax.jit(lambda P: jnp.mean((jax.vmap(F.forecast)(P, VX) - VY) ** 2, (1, 2)))
    else:
        g = F.init_agent(k0); tr, va = days["tr"], days["va"]; n = days["n"]
        val = jax.jit(lambda P: jax.vmap(lambda p, d: -jax.vmap(lambda q: F.rollout(p, q, jax.random.PRNGKey(0), True)[2].sum())(d).mean())(P, va))
    flat, un = ravel_pytree(g); d = flat.size
    tile = lambda p: jax.tree.map(lambda x: jnp.broadcast_to(x, (N,) + x.shape), p)
    P = tile(g); opt = jax.tree.map(lambda x: jnp.broadcast_to(jnp.asarray(x), (N,) + jnp.shape(x)), F.adam_init(g))
    copt = F.adam_init(g); fl = jax.jit(jax.vmap(lambda p: ravel_pytree(p)[0]))
    unv = jax.jit(jax.vmap(un)); held = jnp.zeros((N, d)); stale = np.zeros(N)
    hist, best, bestP, bestr = [], np.inf, P, 0
    for t in range(1, rounds + 1):
        key, a, b = jax.random.split(key, 3); ent = .01 * max(0, 1 - t / rounds)
        if use == "central":
            if kind == "rl": g, copt = F.ppo_central(g, copt, tr, n, a, ent)
            else: g, copt = F.fc_local(g, copt, PX, PY, float(len(PX)), a, g, 0., steps * 3, 64)      # pooled data, 3x the steps of one home
            P = tile(g)
        else:
            ks = jax.random.split(a, N)
            Q, opt = F.fc_local_all(P, opt, X, Y, n, ks, g, mu, steps, 64) if kind == "fc" else F.ppo_local_all(P, opt, tr, n, ks, ent)
            if use is None: P = Q
            else:
                new = fl(Q) - flat; late = sysm.late() & (stale == 0)          # a late home delivers its old update next round
                send = jnp.where((stale > 0)[:, None], held, new); held = new; s_now = stale.copy()
                Lv = val(Q) if "L" in use else jnp.ones(N)
                if kind == "rl": Lv = Lv - Lv.min() + jnp.abs(Lv).mean() if "L" in use else Lv   # return losses may be negative
                if t == 1: norms = np.asarray(jnp.linalg.norm(new, axis=1))
                w = F.eafa_weights(D, Lv, jnp.array(sysm.tau), jnp.array(s_now), use) * jnp.array(~late)
                flat = flat + (w / w.sum()) @ F.protect(send, b, C, sigma, keep)
                g = un(flat); P = tile(g); stale = late.astype(float)
        v = float(val(P).mean()); hist.append(v)
        if v < best - 1e-5: best, bestP, bestr = v, P, t
        if t - bestr >= patience and kind == "fc": break
    conv = next(i + 1 for i, v in enumerate(hist) if v <= best + .01 * abs(best))
    bytes_up = d * 4 if keep == 1 else int(keep * d) * 8                       # value + index when sparse
    mb = 0 if use in (None, "central") else (bytes_up + d * 4) / 1e6
    return bestP, dict(rounds=len(hist), best_round=bestr, converged=conv, params=d, mb_round_home=mb, mb_total_home=mb * conv,
                       val=best, hist=hist, first_update_norm=None if use in (None, "central") else [float(x) for x in norms], epsilon=epsilon(sigma, len(hist)) if sigma > 0 else None)

def make_days(H, P, source="model", tariff=None):
    """Turn measurements and a trained forecaster into control episodes."""
    parts = {}
    for part in ("tr", "va", "te"):
        L = []
        for i, h in enumerate(H):
            lo, hi = dict(tr=(24, h["a"]), va=(h["a"] + 24, h["b"]), te=(h["b"] + 24, h["n"]))[part]
            pos = np.full(h["n"], -1); pos[h["i"]] = np.arange(len(h["i"]))
            st = np.arange(lo, hi - 23, 24); st = st[pos[st - 24] >= 0]                        # needs the day before, without a gap
            fc = np.asarray(jax.jit(F.forecast)(jax.tree.map(lambda q: q[i], P), h["X"][pos[st - 24]]))
            if source == "yesterday": fc = h["X"][pos[st - 24]][:, :, 3]
            if source == "perfect": fc = h["Y"][pos[st - 24]]
            ix = st[:, None] + np.arange(24); me = h["defer"][ix]; m = len(st)
            L.append(dict(base=np.maximum(h["L"][ix] - me.sum(-1), 0), fc=fc, tout=h["tout"][ix], occ=h["occ"][ix], meas=me, need=me.sum(1),
                          price=np.tile(PRICE if tariff is None else np.array(tariff, 'f4'), (m, 1)), T0=np.full(m, 20.5), shift=np.full(m, i % 5), pmax=np.tile(np.array([2.5, 2, 2, 2.5], "f4"), (m, 1))))
        parts[part] = L
    pd_ = lambda L: {k: pad([x[k].astype("f4") for x in L]) for k in L[0]}
    va = [{k: np.resize(v, (16,) + v.shape[1:]) for k, v in x.items()} for x in parts["va"]]
    return dict(tr=pd_(parts["tr"]), n=jnp.array([float(len(x["fc"])) for x in parts["tr"]]), va=pd_(va), te=parts["te"])
def rl_metrics(P, H, days):
    out, prof = [], []
    for i, h in enumerate(H):
        te = {k: jnp.array(v) for k, v in days["te"][i].items()}
        if isinstance(P, str):
            import mpc
            get = lambda: mpc.run_home(te, h["s"], P)
        else: get = (lambda: F.eval_fixed(te, P)) if isinstance(P, int) else (lambda: F.eval_policy(jax.tree.map(lambda q: q[i], P), te))
        g = {k: np.asarray(v) for k, v in get().items()}; prof.append(g.pop("profile"))
        out.append(dict(home=h["name"], days=len(prof[-1]), **{k: float(v.mean()) for k, v in g.items()}))
    prof = [p for p in prof if len(p) >= 14]                             # homes with at least two test weeks
    m = min(map(len, prof)); tot = sum(p[:m] for p in prof)          # day k of every home added up: a made-up street, since the records come from different years
    street = dict(days=m, homes=len(prof), peak=float(tot.max(1).mean()), mean=float(tot.mean()), sum_of_peaks=float(sum(p[:m].max(1).mean() for p in prof)), profile=tot.mean(0).tolist())
    return out, street
