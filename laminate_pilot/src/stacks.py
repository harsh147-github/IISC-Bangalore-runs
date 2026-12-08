"""Stack enumeration, unique plates, hold-out regions and splits (theory 5.5, 8.1).

A "plate" is a unique (n, integer lamination parameters). Splits are made over
plates, so two stacks with identical stiffness can never land in different sets.
"""
from functools import lru_cache

import numpy as np

from .config import CFG
from .laminate import int_params

NS = list(range(CFG["n_min"], CFG["n_max"] + 1))
PAD = -1


def all_codes(n):
    """All 4^n half-stacks, (4^n, n) int8, outer ply first."""
    idx = np.arange(4**n, dtype=np.int64)
    return np.stack([(idx >> (2 * (n - 1 - k))) & 3 for k in range(n)], axis=1).astype(np.int8)


@lru_cache(maxsize=None)
def unique_plates(n):
    """(keys (m, 3) int, representative codes (m, n), index of each stack's plate)."""
    codes = all_codes(n)
    keys, first, inverse = np.unique(int_params(codes), axis=0, return_index=True,
                                     return_inverse=True)
    return keys, codes[first], inverse.ravel()


def xi_of(n):
    return unique_plates(n)[0] / n**3


def in_b2(xi1):
    s = CFG["splits"]
    return s["b2_sign"] * np.asarray(xi1) >= s["b2_threshold"] - 1e-12


def _spread(total, capacity):
    """Share `total` evenly over slots with the given capacities (water filling)."""
    capacity = np.asarray(capacity, dtype=int)
    out = np.zeros(len(capacity), dtype=int)
    left = min(total, int(capacity.sum()))
    while left > 0:
        open_ = np.flatnonzero(out < capacity)
        share = max(left // len(open_), 1)
        for i in open_:
            take = min(share, capacity[i] - out[i], left)
            out[i] += take
            left -= take
    return out


def _three_way(pools, sizes, small_share=(0.7, 0.1, 0.2)):
    """Split per-n pools of plate indices into train/val/test of total `sizes`,
    about equal over n. An n whose pool is too small for an equal share is split
    70/10/20; the shortfall goes to the other n."""
    ns = list(pools)
    total = sum(sizes)
    quota = _spread(total, [len(pools[n]) for n in ns])
    capped = [n for n, k in zip(ns, quota) if k == len(pools[n])]
    counts = {}
    for n in capped:
        c = len(pools[n])
        tr, va = round(small_share[0] * c), round(small_share[1] * c)
        counts[n] = [tr, va, c - tr - va]
    free = [n for n in ns if n not in capped]
    for part in range(3):
        remaining = sizes[part] - sum(counts[n][part] for n in capped)
        room = [len(pools[n]) - sum(counts.get(n, [0, 0, 0])) for n in free]
        for n, k in zip(free, _spread(max(remaining, 0), room)):
            counts.setdefault(n, [0, 0, 0])[part] = int(k)
    out = [[], [], []]
    for n in ns:
        start = 0
        for part in range(3):
            k = counts[n][part]
            out[part] += [(n, int(i)) for i in pools[n][start:start + k]]
            start += k
    return out


def make_splits():
    """Dict of lists of (n, plate index)."""
    s = CFG["splits"]
    rng = np.random.default_rng(CFG["seeds"]["stacks"])
    inside, b2_pool, b1_pool = {}, {}, None
    for n in NS:
        b2 = in_b2(xi_of(n)[:, 0])
        free = rng.permutation(np.flatnonzero(~b2))
        if n < CFG["n_max"]:
            inside[n] = free
            b2_pool[n] = rng.permutation(np.flatnonzero(b2))
        else:
            b1_pool = free
    # hold-out operator: n = 3..9 outside B2
    train, val, test_a = _three_way(inside, [s["train_stacks"], s["val_stacks"],
                                             s["testA_stacks"]])
    test_b1 = [(CFG["n_max"], int(i)) for i in b1_pool[:s["testB_stacks"]]]
    quota = _spread(s["testB_stacks"], [len(b2_pool[n]) // 2 for n in b2_pool])
    test_b2 = [(n, int(i)) for n, k in zip(b2_pool, quota) for i in b2_pool[n][:k]]
    # Test C: new loads on unseen plates of the training region (a subset of A)
    pick = rng.permutation(len(test_a))[:s["testC_stacks"]]
    test_c = [test_a[i] for i in sorted(pick)]
    # full operator: all n, any region, never a test plate
    held = set(test_a) | set(test_b1) | set(test_b2)
    full = {}
    for n in NS:
        free = np.array([i for i in range(len(unique_plates(n)[0])) if (n, i) not in held])
        full[n] = rng.permutation(free)
    train_full, val_full, _ = _three_way(full, [s["train_stacks"], s["val_stacks"], 0],
                                         small_share=(0.9, 0.1, 0.0))
    return {"train_hold": train, "val_hold": val, "train_full": train_full,
            "val_full": val_full, "A": test_a, "B1": test_b1, "B2": test_b2,
            "C": test_c}


def plate_arrays(plates):
    """codes padded to n_max with PAD, n, xi (m, 3), h for a list of (n, index)."""
    nmax = CFG["n_max"]
    codes = np.full((len(plates), nmax), PAD, dtype=np.int8)
    n_arr = np.array([n for n, _ in plates])
    xi = np.zeros((len(plates), 3))
    for row, (n, i) in enumerate(plates):
        keys, reps, _ = unique_plates(n)
        codes[row, :n] = reps[i]
        xi[row] = keys[i] / n**3
    h = 2 * n_arr * CFG["material"]["ply_t"]
    return codes, n_arr, xi, h
