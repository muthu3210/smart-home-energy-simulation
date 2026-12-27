"""Federated Dual-Layer Learning: Bi-LSTM forecaster, PPO scheduler, EAFA, client-side noise."""
from functools import partial
import jax, jax.numpy as jnp, numpy as np
from jax.flatten_util import ravel_pytree

# ---------- networks ----------
def dense(k, i, o, scale=1.0):
    return dict(w=jax.random.orthogonal(k, max(i, o))[:i, :o] * scale, b=jnp.zeros(o))
def lstm(k, i, h):
    u = jnp.sqrt(6 / (i + h + 4 * h))
    return dict(w=jax.random.uniform(k, (i + h, 4 * h), minval=-u, maxval=u),
                b=jnp.zeros(4 * h).at[h:2 * h].set(1.0))
def run_lstm(p, x, rev):
    h = p["b"].size // 4
    def step(c, xt):
        hh, cc = c
        i, f, g, o = jnp.split(jnp.concatenate([xt, hh], -1) @ p["w"] + p["b"], 4, -1)
        cc = jax.nn.sigmoid(f) * cc + jax.nn.sigmoid(i) * jnp.tanh(g)
        hh = jax.nn.sigmoid(o) * jnp.tanh(cc)
        return (hh, cc), hh
    z = jnp.zeros((x.shape[1], h))
    return jax.lax.scan(step, (z, z), x, reverse=rev)[1]
NIN = 9   # price, temperature, occupancy, load, two appliance states, sine and cosine of the hour, weekend
def init_forecaster(k, h=64):
    k = jax.random.split(k, 5)
    return dict(f1=lstm(k[0], NIN, h), b1=lstm(k[1], NIN, h), f2=lstm(k[2], 2 * h, h),
                b2=lstm(k[3], 2 * h, h), out=dense(k[4], 2 * h, 1, 0.1))
def forecast(p, x, key=None, drop=0.2):
    """x (batch, 24, 9) -> (batch, 24)."""
    x = x.transpose(1, 0, 2)
    for l in ("1", "2"):
        x = jnp.concatenate([run_lstm(p["f" + l], x, False), run_lstm(p["b" + l], x, True)], -1)
        if key is not None:
            key, s = jax.random.split(key)
            x = x * jax.random.bernoulli(s, 1 - drop, x.shape) / (1 - drop)
    return (x @ p["out"]["w"] + p["out"]["b"])[..., 0].T
def init_mlp(k, i, o, last):
    k = jax.random.split(k, 4)
    return [dense(k[0], i, 128, 1.4), dense(k[1], 128, 64, 1.4), dense(k[2], 64, 32, 1.4), dense(k[3], 32, o, last)]
def mlp(p, x):
    for q in p[:-1]: x = jax.nn.relu(x @ q["w"] + q["b"])
    return x @ p[-1]["w"] + p[-1]["b"]

# ---------- AdamW ----------
def adam_init(p): z = jax.tree.map(jnp.zeros_like, p); return (z, z, 0)
def adam(p, g, st, lr, wd=1e-4):
    m, v, t = st; t = t + 1
    m = jax.tree.map(lambda a, b: .9 * a + .1 * b, m, g)
    v = jax.tree.map(lambda a, b: .999 * a + .001 * b * b, v, g)
    p = jax.tree.map(lambda q, a, b: q - lr * (a / (1 - .9 ** t) / (jnp.sqrt(b / (1 - .999 ** t)) + 1e-8) + wd * q), p, m, v)
    return p, (m, v, t)
def clip(g, c):
    n = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree.leaves(g))); s = jnp.minimum(1, c / (n + 1e-9))
    return jax.tree.map(lambda x: x * s, g)

# ---------- aggregation ----------
def eafa_weights(D, L, tau, stale, use=("D", "L", "tau", "stale")):
    """Eqs. (11)-(12) of the paper. FedAvg is use=("D",)."""
    w = jnp.ones_like(L)
    if "D" in use: w = w * D
    if "L" in use: w = w / L
    if "tau" in use: w = w / jnp.log1p(tau)
    if "stale" in use: w = w / (1 + stale)
    return w / w.sum()
def protect(delta, key, C, sigma, keep):
    """Clip, add noise, then keep the largest entries (post-processing). delta (N, d)."""
    if C is not None:
        delta = delta * jnp.minimum(1, C / (jnp.linalg.norm(delta, axis=1, keepdims=True) + 1e-12))
        delta = delta + sigma * C * jax.random.normal(key, delta.shape)
    if keep < 1:
        k = int(keep * delta.shape[1]); th = jax.lax.top_k(jnp.abs(delta), k)[0][:, -1:]
        delta = jnp.where(jnp.abs(delta) >= th, delta, 0)
    return delta

# ---------- local forecaster training ----------
@partial(jax.jit, static_argnames=("steps", "batch"))
def fc_local(p, opt, X, Y, n, key, ref, mu, steps, batch):
    """`steps` AdamW steps on one home; mu > 0 adds the FedProx term."""
    def loss(q, x, y, k):
        prox = sum(jnp.sum((a - b) ** 2) for a, b in zip(jax.tree.leaves(q), jax.tree.leaves(ref)))
        return jnp.mean((forecast(q, x, k) - y) ** 2) + mu / 2 * prox
    def one(c, k):
        q, o = c; a, b = jax.random.split(k)
        i = (jax.random.uniform(a, (batch,)) * n).astype(int)
        return adam(q, clip(jax.grad(loss)(q, X[i], Y[i], b), 1.0), o, 1e-3), None
    return jax.lax.scan(one, (p, opt), jax.random.split(key, steps))[0]
fc_local_all = jax.jit(jax.vmap(fc_local, in_axes=(0, 0, 0, 0, 0, 0, None, None, None, None)), static_argnums=(8, 9))

# ---------- home environment ----------
ENV = dict(Tset=21.0, band=1.0, RC=16.0, Cth=4.0, cop=3.0, lam1=.5, lam2=1.0, lam3=.3)
def home_step(st, a, d, t):
    """One hour. st=(T, remaining[3], peak, energy). a: power of 4 appliances, kW."""
    T, rem, peak, e = st; E = ENV
    mode = jnp.where(d["tout"][t] < E["Tset"], 1.0, -1.0)      # heat or cool
    T2 = T + (d["tout"][t] - T) / E["RC"] + mode * E["cop"] * a[0] / E["Cth"]
    use = jnp.minimum(a[1:], rem); rem2 = rem - use
    unmet = jnp.where(t == 23, rem2.sum(), 0.0)
    total = d["base"][t] + a[0] + use.sum() + unmet             # unmet energy is still bought, at 23:00
    dev = jnp.maximum(0, jnp.abs(T2 - E["Tset"]) - E["band"])
    viol = (unmet > .1 * d["need"].sum() + 1e-6).astype(float)
    cost = d["price"][t] * total
    # heat missing (or, in cooling weather, surplus) at midnight has to be bought back in the first hours of the next day
    owed = jnp.where(t == 23, d["price"][0] * E["Cth"] / E["cop"] * mode * (E["Tset"] - T2), 0.0)
    r = -(cost + owed + E["lam1"] * dev + E["lam2"] * viol + E["lam3"] * jnp.maximum(0, total - peak))
    return (T2, rem2, jnp.maximum(peak, total), e + total), r, dict(cost=cost, total=total, disc=(dev > .05).astype(float), viol=viol)
def observe(st, d, t):
    T, rem, peak, e = st; h = 2 * jnp.pi * t / 24
    later = jnp.where(jnp.arange(24) >= t, d["fc"], -jnp.inf).max()
    nextp = d["price"][jnp.minimum(t + jnp.arange(1, 7), 23)].mean()
    return jnp.concatenate([jnp.array([d["fc"][t], later, d["price"][t] * 3, nextp * 3, e / 20, d["occ"][t],
        (T - ENV["Tset"]) / 3, (d["tout"][t] - 10) / 10, peak / 3, jnp.sin(h), jnp.cos(h)]), rem])
OBS = 14
def init_state(d): return (d["T0"], d["need"], jnp.array(0.0), jnp.array(0.0))
def init_agent(k):
    a, b = jax.random.split(k)
    return dict(pi=init_mlp(a, OBS, 4, .01), v=init_mlp(b, OBS, 1, 1.0), logstd=-.5 * jnp.ones(4))
def logp(p, o, z): 
    m = mlp(p["pi"], o); s = p["logstd"]
    return jnp.sum(-.5 * ((z - m) / jnp.exp(s)) ** 2 - s - .9189385, -1)
def rollout(p, d, key, greedy=False):
    def step(c, x):
        st, = c; t, k = x; o = observe(st, d, t); m = mlp(p["pi"], o)
        z = m if greedy else m + jnp.exp(p["logstd"]) * jax.random.normal(k, (4,))
        st, r, info = home_step(st, jax.nn.sigmoid(z) * d["pmax"], d, t)
        return (st,), (o, z, r, info)
    (end,), out = jax.lax.scan(step, (init_state(d),), (jnp.arange(24), jax.random.split(key, 24)))
    return out + (end[0],)
def gae(p, o, r, g=.99, lam=.95):
    v = mlp(p["v"], o)[..., 0]; nv = jnp.append(v[1:], 0.0); dl = r + g * nv - v
    adv = jax.lax.scan(lambda a, x: (x + g * lam * a,) * 2, 0.0, dl, reverse=True)[1]
    return adv, adv + v
def ppo_grad(p, o, z, old, adv, ret, ent):
    def loss(q):
        lp = logp(q, o, z); rt = jnp.exp(lp - old); A = (adv - adv.mean()) / (adv.std() + 1e-6)
        return -jnp.mean(jnp.minimum(rt * A, jnp.clip(rt, .8, 1.2) * A)) + .5 * jnp.mean((mlp(q["v"], o)[..., 0] - ret) ** 2) - ent * q["logstd"].sum()
    return clip(jax.grad(loss)(p), .5)
def pick(days, i): return jax.tree.map(lambda x: x[i], days)
def collect(p, days, n, key, B=32):
    a, b, c = jax.random.split(key, 3); i = (jax.random.uniform(a, (B,)) * n).astype(int)
    ep = dict(pick(days, i), T0=jax.random.uniform(c, (B,), minval=19.5, maxval=22.5))      # days start warm or cool
    o, z, r, _, _ = jax.vmap(rollout, (None, 0, 0))(p, ep, jax.random.split(b, B))
    adv, ret = jax.vmap(gae, (None, 0, 0))(p, o, r)
    f = lambda x: x.reshape(-1, *x.shape[2:])
    return f(o), f(z), logp(p, f(o), f(z)), f(adv), f(ret)
@jax.jit
def ppo_local(p, opt, days, n, key, ent):
    """One batch of 32 episodes, ten PPO passes, on one home."""
    bt = collect(p, days, n, key)
    def one(c, _): q, o = c; return adam(q, ppo_grad(q, *bt, ent), o, 3e-4, 0.0), None
    return jax.lax.scan(one, (p, opt), None, 10)[0]
ppo_local_all = jax.jit(jax.vmap(ppo_local, (0, 0, 0, 0, 0, None)))
@jax.jit
def ppo_central(p, opt, days, n, key, ent):
    """One agent trained on the pooled experience of every home."""
    bt = jax.vmap(collect, (None, 0, 0, 0))(p, days, n, jax.random.split(key, n.shape[0]))
    bt = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), bt)
    def one(c, _): q, o = c; return adam(q, ppo_grad(q, *bt, ent), o, 3e-4, 0.0), None
    return jax.lax.scan(one, (p, opt), None, 10)[0]

# ---------- fixed controllers ----------
def thermostat(T, tout, tset, pm):
    hold = jnp.abs(tset - tout) / ENV["RC"] * ENV["Cth"] / ENV["cop"]
    sign = jnp.where(tout < ENV["Tset"], 1.0, -1.0)
    return jnp.clip(hold + sign * (tset - T) * ENV["Cth"] / ENV["cop"], 0, pm)
def fixed(d, kind):
    """kind 0: appliances run when the household ran them. kind 1: time-of-use rule.
    kind 2: as 0, but with the heat pump held at the cheap edge of the comfort band.
    kind 3: as 1, but each home starts chores at its own hour, and the set-point returns over four hours."""
    order = jnp.argsort(jnp.argsort(d["price"] + jnp.arange(24) * 1e-6)); top = d["price"] >= d["price"].max() - 1e-6
    last = 23 - jnp.argmax(top[::-1])
    def step(st, t):
        T, rem, _, _ = st; sign = jnp.where(d["tout"][t] < ENV["Tset"], 1.0, -1.0)
        back = jnp.where(t > last, jnp.clip(1 - (t - last) / 5, 0, 1), 0.0)
        low = jnp.where(kind == 2, 1.0, jnp.where((kind == 1) | (kind == 3), jnp.where(top[t], 1.0, jnp.where(kind == 3, back, 0.0)), 0.0))
        first = jnp.where(kind == 3, d["shift"], 0)
        runs = jnp.where((kind == 1) | (kind == 3), jnp.where((order[t] < 7) & (order[t] >= first), d["pmax"][1:], 0.0), d["meas"][t])
        st, r, info = home_step(st, jnp.concatenate([thermostat(T, d["tout"][t], ENV["Tset"] - low * sign, d["pmax"][0])[None], runs]), d, t)
        return st, info
    end, info = jax.lax.scan(step, init_state(d), jnp.arange(24)); return info, end[0]
def summary(i):
    return dict(cost=i["cost"].sum(-1), peak=i["total"].max(-1), disc=i["disc"].mean(-1) * 100, viol=i["viol"].sum(-1) * 100, energy=i["total"].sum(-1), profile=i["total"])
def chain(one, days):
    """Play the test days in order; each day starts at the temperature at which the last one ended."""
    def day(T, d): info, end = one(dict(d, T0=T)); return end, info
    return summary(jax.lax.scan(day, jnp.array(ENV["Tset"]), {k: v for k, v in days.items() if k != "T0"})[1])
@jax.jit
def eval_policy(p, days):
    return chain(lambda d: (lambda q: (q[3], q[4]))(rollout(p, d, jax.random.PRNGKey(0), True)), days)
eval_fixed = jax.jit(lambda days, kind: chain(lambda d: fixed(d, kind), days))
