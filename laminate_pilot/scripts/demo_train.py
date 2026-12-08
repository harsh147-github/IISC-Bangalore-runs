"""Train small DEMO models for the visualiser (reduced data, few epochs).

These are not pilot results: they live in runs_demo/ and data_demo/, nothing in
src/evaluate.py reads them, and no choice may be changed because of them.

    python -m scripts.demo_train [--minutes 20]
"""
import argparse
import time

from src import data
from src.config import ROOT
from src.train import train

DATA_DEMO = ROOT / "data_demo"
RUNS_DEMO = ROOT / "runs_demo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=0.2)
    ap.add_argument("--v2-epochs", type=int, default=120)
    ap.add_argument("--v1-epochs", type=int, default=40)
    a = ap.parse_args()
    t0 = time.perf_counter()
    if not (DATA_DEMO / "generation_times.json").exists():
        data.build(DATA_DEMO, scale=a.scale)
    for variant, epochs in (("FREQ", 400), ("V2", a.v2_epochs), ("V1", a.v1_epochs),
                            ("V0", a.v1_epochs)):
        train(variant, "full", 0, DATA_DEMO, RUNS_DEMO, epochs=epochs, quiet=variant == "FREQ")
        print(f"{variant} done at {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
