import numpy as np

# fraction bits and smallest normal exponent for each format
FORMATS = {"fp32": (23, -126), "bf16": (7, -126), "fp16": (10, -14)}

def round_to_format(x, m, e_min, stochastic=False, rng=None):
    """Rounds x to the closest number that a format with m fraction bits can hold.
    e_min is the smallest normal exponent of the format. Normally it rounds to
    nearest, but with stochastic=True it rounds up or down at random, which
    needs a random generator rng. Returns the rounded numbers."""
    x = np.asarray(x, dtype=np.float64)
    _, exponent = np.frexp(x)
    # numbers below the smallest normal exponent all use the same spacing
    exponent = np.maximum(exponent - 1, e_min)
    # gap between neighboring numbers near x
    gap = np.ldexp(1.0, exponent - m)
    scaled = x / gap
    if stochastic:
        below = np.floor(scaled)
        scaled = below + (rng.random(scaled.shape) < scaled - below)
    else:
        scaled = np.round(scaled)
    return scaled * gap

def run_v(g2, beta2, m, e_min, v0=1.0, stochastic=False, rng=None):
    """Runs the second moment update on a list of squared gradients g2.
    It does it twice, once exactly and once with v rounded after every step
    to a format with m fraction bits. Returns the exact values and the
    stored values, one of each for every step."""
    v_exact = v0
    v_stored = v0
    exact = []
    stored = []
    for g2_t in g2:
        v_exact = beta2 * v_exact + (1 - beta2) * g2_t
        v_stored = beta2 * v_stored + (1 - beta2) * g2_t
        # only the stored one gets rounded
        v_stored = float(round_to_format(v_stored, m, e_min, stochastic, rng))
        exact.append(v_exact)
        stored.append(v_stored)
    return np.array(exact), np.array(stored)