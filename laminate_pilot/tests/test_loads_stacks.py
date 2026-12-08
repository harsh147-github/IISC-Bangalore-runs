"""T3 gates."""
import numpy as np

from src import loads, stacks
from src.config import CFG
from src.laminate import xi_from_codes


def test_loads_reproducible_and_shaped():
    for fam in ["train", *loads.FAMILIES]:
        q1 = loads.sample(fam, 5, np.random.default_rng(1))
        q2 = loads.sample(fam, 5, np.random.default_rng(1))
        assert q1.shape == (5, 512) and np.array_equal(q1, q2)
        assert np.all(np.abs(q1).max(axis=1) > 0)


def test_strip_force_matches_area():
    """Cell fractions integrate to (band area on the plate) x amplitude."""
    q = loads.strip(1.0, 0.25, 0.125, 0.0, 0.015, sub=64)
    area = q.sum() * (0.5 / 32) * (0.25 / 16)
    assert abs(area / (0.5 * 0.015) - 1) < 0.03


def test_design_set():
    named, rand, fam = loads.design_loads()
    assert named.shape == (3, 512) and rand.shape == (17, 512)
    assert [fam.count(f) for f in loads.FAMILIES] == [3, 3, 3, 3, 3, 2]
    assert np.allclose(loads.design_set(0.25)[3:], 0.25 * rand)


def test_unique_plates():
    total = sum(len(stacks.unique_plates(n)[0]) for n in stacks.NS)
    assert total == 1_179_122
    keys, reps, inv = stacks.unique_plates(6)
    assert np.allclose(xi_from_codes(reps), keys / 6**3)
    assert len(inv) == 4**6


def test_splits_disjoint_and_in_region():
    sp = stacks.make_splits()
    s = CFG["splits"]
    assert len(sp["train_hold"]) == s["train_stacks"]
    assert len(sp["val_hold"]) == s["val_stacks"]
    assert len(sp["A"]) == s["testA_stacks"]
    assert len(sp["B1"]) == len(sp["B2"]) == s["testB_stacks"]
    assert len(sp["C"]) == s["testC_stacks"] and set(sp["C"]) <= set(sp["A"])
    assert len(sp["train_full"]) == s["train_stacks"]
    for name, group in sp.items():
        assert len(set(group)) == len(group), name
    tests = set(sp["A"]) | set(sp["B1"]) | set(sp["B2"])
    assert not set(sp["train_hold"]) & set(sp["val_hold"])
    assert not set(sp["train_full"]) & set(sp["val_full"])
    for name in ("train_hold", "val_hold", "train_full", "val_full"):
        assert not set(sp[name]) & tests, name
    for name in ("train_hold", "val_hold", "A", "B1"):
        _, n, xi, _ = stacks.plate_arrays(sp[name])
        assert not stacks.in_b2(xi[:, 0]).any(), name
        assert np.all(n == 10) if name == "B1" else np.all(n <= 9)
    assert stacks.in_b2(stacks.plate_arrays(sp["B2"])[2][:, 0]).all()
    assert stacks.make_splits() == sp
