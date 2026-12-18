"""Best-of-n under a deterministic binary verifier with uniform tie-breaking (research/derivations.md §4)."""
import math


def bon_pass_prob(p, n):
    return 1.0 - (1.0 - p) ** n


def bon_kl(p, n):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    q = bon_pass_prob(p, n)
    kl = q * math.log(q / p)
    if q < 1.0:
        kl += (1.0 - q) * math.log((1.0 - q) / (1.0 - p))
    return max(kl, 0.0)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)
