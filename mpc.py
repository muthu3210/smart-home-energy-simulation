"""Model predictive control as a benchmark: every hour, solve a linear program for the rest of the day and apply its first step.
The controller knows the thermal model, the tariff, the day's chores and the outdoor temperature exactly.
fc="model" uses the learned load forecast for the uncontrolled load; fc="perfect" uses the measured one."""
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
import fdll as F
E = F.ENV
def plan(T, rem, m0, t0, d, base):
    n = 24 - t0; k = np.arange(n); tt = t0 + k; pr = d["price"][tt]; to = d["tout"][tt]; mode = np.where(to < E["Tset"], 1.0, -1.0)
    # variables: heat a[n], chores u[3n], temperature T[n], excess dev[n], peak rise g, unmet chores w[3]
    iT, iD, ig, iw = 4 * n, 5 * n, 6 * n, 6 * n + 1; N = iw + 3
    c = np.zeros(N); c[:n] = pr; c[n:4 * n] = np.tile(pr, 3); c[iD:iD + n] = E["lam1"]; c[ig] = E["lam3"]; c[iw:] = 10.0
    c[iT + n - 1] -= d["price"][0] * E["Cth"] / E["cop"] * mode[-1]
    A = sp.lil_matrix((n + 3, N)); b = np.zeros(n + 3); al = 1 - 1 / E["RC"]
    for i in range(n):
        A[i, iT + i] = 1; A[i, i] = -mode[i] * E["cop"] / E["Cth"]; b[i] = to[i] / E["RC"]
        if i: A[i, iT + i - 1] = -al
        else: b[i] += al * T
    for j in range(3): A[n + j, n * (1 + j):n * (2 + j)] = 1; A[n + j, iw + j] = 1; b[n + j] = rem[j]
    G = sp.lil_matrix((3 * n, N)); h = np.zeros(3 * n)
    for i in range(n):
        G[i, iT + i] = 1; G[i, iD + i] = -1; h[i] = E["Tset"] + E["band"]
        G[n + i, iT + i] = -1; G[n + i, iD + i] = -1; h[n + i] = -(E["Tset"] - E["band"])
        for q in range(4): G[2 * n + i, q * n + i] = 1
        G[2 * n + i, ig] = -1; h[2 * n + i] = m0 - base[tt[i]]
    hi = np.concatenate([np.full(n, d["pmax"][0, 0]), np.repeat(d["pmax"][0, 1:], n), np.full(n, np.inf), np.full(n + 4, np.inf)])
    lo = np.zeros(N); lo[iT:iT + n] = -np.inf
    x = linprog(c, G.tocsr(), h, A.tocsr(), b, np.c_[lo, hi], method="highs").x
    return np.array([x[0], x[n], x[2 * n], x[3 * n]])
def run_home(te, scale, fc="model"):
    out = {k: [] for k in ("cost", "peak", "disc", "viol", "energy", "profile")}; T = E["Tset"]; days = len(te["fc"])
    for q in range(days):
        d = {k: np.asarray(te[k][q], "f8") for k in ("price", "tout", "base", "need")}; d["pmax"] = np.asarray(te["pmax"][q], "f8")[None]
        # the forecast covers all load; the day's known chore energy is taken off in proportion
        f = np.maximum(np.asarray(te["fc"][q], "f8") * scale, 0); f = f * max(1 - d["need"].sum() / max(f.sum(), 1e-6), 0.2) if fc == "model" else d["base"]
        rem = d["need"].copy(); pk = 0.0; tot = []; disc = []; cost = 0
        for t in range(24):
            a = np.clip(plan(T, rem, pk, t, d, f), 0, d["pmax"][0]); mode = 1.0 if d["tout"][t] < E["Tset"] else -1.0
            T = T + (d["tout"][t] - T) / E["RC"] + mode * E["cop"] * a[0] / E["Cth"]; use = np.minimum(a[1:], rem); rem = rem - use
            un = rem.sum() if t == 23 else 0.0; L = d["base"][t] + a[0] + use.sum() + un; pk = max(pk, L); tot.append(L); cost += d["price"][t] * L
            disc.append(abs(T - E["Tset"]) - E["band"] > .05)
        for k, v in (("cost", cost), ("peak", pk), ("disc", np.mean(disc) * 100), ("viol", float(un > .1 * d["need"].sum() + 1e-6) * 100), ("energy", sum(tot)), ("profile", tot)): out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}
