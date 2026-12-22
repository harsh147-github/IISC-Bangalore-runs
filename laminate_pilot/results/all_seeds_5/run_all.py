"""Phase 3 step 5: evaluate + design + summarise for the five-seed set into results/all_seeds_5/ (results/all_seeds/ untouched).
Stages copies of best.pt/done.json/log.csv of every run in a folder outside OneDrive, renaming the tuned V0 runs to V0t_full_s0..4
(V0t_full_s0 = the best tune run, V0t_full_s1..4 = V0tuned_s1..4) so that src.evaluate / src.design (unchanged) treat "V0t" as a model.
    python results/all_seeds_5/run_all.py [stage|evaluate|design|summarise]    (one job at a time, in this order)
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGE = Path("C:/Users/ADMIN/AppData/Local/Temp/runs5_stage")
OUT = ROOT / "results" / "all_seeds_5"
KEEP = ("best.pt", "done.json", "log.csv")


EXTRA = [Path("C:/Users/ADMIN/AppData/Local/Temp/kg_dl_seeds34/ex"), Path("C:/Users/ADMIN/AppData/Local/Temp/kg_dl_abl3/ex")]
CHOICE = Path("C:/Users/ADMIN/AppData/Local/Temp/kg_dl_abl3/tune_runs/tune_choice.json")


def stage():
    """Copy best.pt/done.json/log.csv of existing runs\\ and of the two downloaded Kaggle outputs (read from where they were
    unzipped, outside runs\\) into STAGE. Nothing is written under runs\\."""
    STAGE.mkdir(exist_ok=True)
    choice = json.loads(CHOICE.read_text())["chosen"]
    mapping = {}
    for root in [ROOT / "runs"] + EXTRA:
        for d in sorted(root.iterdir()):
            if not d.is_dir() or not (d / "done.json").exists() or not (d / "best.pt").exists():
                continue
            if d.name.startswith("V0tune_"):
                if d.name == f"V0tune_{choice}":
                    mapping[d] = "V0t_full_s0"
                continue
            if d.name.startswith("V0tuned_s"):
                mapping[d] = "V0t_full_s" + d.name.rsplit("_s", 1)[1]
                continue
            if d.name in mapping.values():
                raise SystemExit("duplicate run name " + d.name)
            mapping[d] = d.name
    for src, dst in mapping.items():
        (STAGE / dst).mkdir(exist_ok=True)
        for f in KEEP:
            shutil.copy2(src / f, STAGE / dst / f)
    print(len(mapping), "runs staged;", sorted(v for v in mapping.values() if v.startswith("V0t")))


def run(args):
    r = subprocess.run([sys.executable, "-u"] + args, cwd=ROOT)
    assert r.returncode == 0, args


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("stage", "all"):
        stage()
    if step in ("evaluate", "all"):
        run(["-m", "src.evaluate", "--data", "data", "--runs", str(STAGE), "--out", str(OUT)])
    if step in ("design", "all"):
        run(["-m", "src.design", "--runs", str(STAGE), "--out", str(OUT)])
    if step in ("summarise", "all"):
        shutil.copy2(ROOT / "results" / "all_seeds" / "summarise.py", OUT / "summarise.py")
        run([str(OUT / "summarise.py")])
