"""Checks the code runs and learns. Uses invented data: its numbers must never be reported."""
import time, numpy as np, jax.numpy as jnp
import run as R, fdll as F
from privacy import epsilon
assert abs(epsilon(1.2, 22) - 23.64) < .01
w = F.eafa_weights(jnp.array([1., 3.]), jnp.ones(2), jnp.ones(2) * 9, jnp.zeros(2)); assert np.allclose(w, [.25, .75])   # reduces to FedAvg
r = np.random.default_rng(0); homes = {}
for i in range(4):
    n = 120 * 24; h = np.arange(n) % 24
    d = np.zeros((n, 3)); [d.__setitem__((np.arange(120) * 24 + r.integers(17, 21, 120), j), 1.0) for j in range(3)]
    load = .3 + .5 * np.exp(-(h - 19 + i) ** 2 / 8) + .1 * r.random(n) + d.sum(1)
    homes[f"fake {i}"] = dict(load=load.astype("f4"), defer=d.astype("f4"), status=(d[:, :2] > 0).astype("f4"), tout=(8 + 4 * np.sin(h / 24 * 6.28)).astype("f4"),
                              weekend=(np.arange(n) // 24 % 7 >= 5).astype("f4"), t=np.arange(n))
H = R.prepare(homes); t = time.time()
P, i = R.federate("fc", H, 0, 4, ("D", "L", "tau", "stale")); print("forecast s", round(time.time() - t, 1), "val", i["hist"][0], "->", i["val"], "params", i["params"])
m = R.fc_metrics(P, H, "te"); print("rmse", [round(x["rmse"]) for x in m], "persistence", [round(x["rmse"]) for x in R.persistence(H)])
days = R.make_days(H, P); base = R.rl_metrics(0, H, days); rule = R.rl_metrics(1, H, days); t = time.time()
Q, j = R.federate("rl", H, 0, 60, ("D", "L", "tau", "stale"), days=days); print("rl s", round(time.time() - t, 1), "val", j["hist"][0], "->", j["val"], "params", j["params"])
rl = R.rl_metrics(Q, H, days); plan = R.rl_metrics("model", H, days)
for n, (x, _) in (("none", base), ("rule", rule), ("agent", rl), ("mpc", plan)): print(n, {k: round(np.mean([q[k] for q in x]), 2) for k in ("cost", "peak", "disc", "viol", "energy")})
