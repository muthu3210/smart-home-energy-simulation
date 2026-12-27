"""Exact (epsilon, delta) of T full-participation Gaussian releases (Balle & Wang, 2018)."""
import math
from scipy.stats import norm

def delta(eps, sigma, rounds):
    s = sigma / math.sqrt(rounds)
    return norm.cdf(.5 / s - eps * s) - math.exp(eps + norm.logcdf(-.5 / s - eps * s))

def epsilon(sigma, rounds, target=1e-5):
    if sigma <= 0: return math.inf
    m = rounds / sigma ** 2                 # mu^2; upper bound for the search
    lo, hi = 0.0, m / 2 + math.sqrt(2 * m * math.log(1 / target)) + 1
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if delta(mid, sigma, rounds) > target else (lo, mid)
    return hi
