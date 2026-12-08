# IISC-Bangalore-runs

## Laminate neural-operator pilot

Lightest feasible symmetric lay-up of a simply supported 0.5 m x 0.25 m carbon/epoxy plate, and the
number of queries after which a neural operator repays its cost against Ritz and FE solvers.

- [Theory](Laminate%20neural-operator%20pilot%20formulation%20from%20scratch.md)
- [Coding brief](CLAUDE_CODE_laminate_pilot.md)
- [Preregistration](laminate_pilot/results/preregistration.md) (frozen limits, metrics, deviations)
- Code: [laminate_pilot/](laminate_pilot/)

### Set up (this machine)

```bash
python -m venv .venv --system-site-packages     # Python 3.11 or 3.12
.venv/Scripts/python -m pip install -r laminate_pilot/requirements.txt -r laminate_pilot/requirements-extra.txt
cd laminate_pilot
../.venv/Scripts/python -m pytest -q tests
../.venv/Scripts/python -m src.truth sweep       # about 10 min on 8 cores
```

### Live visualiser

```bash
cd laminate_pilot
../.venv/Scripts/python viz/server.py            # opens http://127.0.0.1:8765
../.venv/Scripts/python viz/record.py            # writes results/animation.mp4
```

It shows the lay-up, load, deflection and ply-stress contours, the network's neuron values, and the
design check, all computed live. It uses trained runs from `runs/` if present, otherwise the demo
model from `runs_demo/` (see below), otherwise an untrained network, and states which.

Demo model (small data set, for looking at, **not** a pilot result):

```bash
../.venv/Scripts/python -m scripts.demo_train
```

### Full runs on the SLURM cluster

From `laminate_pilot/` on the cluster:

1. Set the partition in `scripts/*.slurm` and the module lines in `scripts/env.sh`.
2. `bash scripts/setup_env.sh`
3. `sbatch scripts/00_data.slurm` (exhaustive truth, then the data set)
4. `sbatch scripts/10_train.slurm` (55 runs; resumable, submit again if wall time is hit)
5. `sbatch scripts/20_evaluate.slurm` (metrics, design runs, break-even, `REPORT.md`)

The break-even timings must all come from one machine, so run steps 3-5 on the same node type.
After step 5, write `results/reading.md` (what the results show and do not show) and re-run
`python -m src.report`.
