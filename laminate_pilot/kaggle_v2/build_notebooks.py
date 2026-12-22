"""Builds the two Kaggle notebooks and the dataset zip for GOAL_pilot_fixes.md phase 3. src/ is only copied."""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KV = ROOT / "kaggle_v2"
OWNER = "harshsonawane147"

SETUP = r'''# 1) Copy the pilot code from the attached dataset into /kaggle/working
import os, shutil, glob, subprocess, sys, time, threading, json
WORK = '/kaggle/working/laminate_pilot'
src_dirs = [d for d in glob.glob('/kaggle/input/**/src', recursive=True) if os.path.isdir(d)]
assert src_dirs, 'No src/ folder found under /kaggle/input. Attach the laminate-pilot dataset.'
code_root = os.path.dirname(sorted(src_dirs, key=len)[0])
print('Using code root:', code_root)
if os.path.exists(WORK):
    shutil.rmtree(WORK)
shutil.copytree(code_root, WORK, ignore=shutil.ignore_patterns('runs', '__pycache__'))
os.chdir(WORK)
subprocess.run(['nvidia-smi'])
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())
assert torch.cuda.device_count() >= 1
t0 = time.time()
r = subprocess.run([sys.executable, '-m', 'src.data', 'build'], cwd=WORK)
print('data build rc', r.returncode, 'in', round(time.time() - t0), 's')
assert r.returncode == 0
START = time.time()
SESSION_BUDGET_H = 11.3
MAX_HOURS = 4.0
NGPU = max(1, torch.cuda.device_count())

def read_runs(name):
    return [(l.split()[0], l.split()[1], int(l.split()[2])) for l in open(os.path.join(WORK, 'scripts', name)) if l.strip()]

def run_queue(runs, root, tag):
    """runs: (variant, op, seed); root: code folder (has src/, config.yaml, data/). One queue per GPU."""
    queues = {g: runs[g::NGPU] for g in range(NGPU)}
    def worker(gpu, q):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        for v, op, seed in q:
            name = '%s_%s_s%d' % (v, op, seed)
            if os.path.exists(os.path.join(root, 'runs', name, 'done.json')):
                continue
            left = SESSION_BUDGET_H - (time.time() - START) / 3600
            if left < 0.25:
                print('[%s gpu%d] out of time, skipping %s' % (tag, gpu, name), flush=True); continue
            hours = round(min(MAX_HOURS, left - 0.1), 2)
            cmd = [sys.executable, '-m', 'src.train', '--variant', v, '--op', op, '--seed', str(seed), '--max-hours', str(hours)]
            print('[%s gpu%d] start %s at %.2f h' % (tag, gpu, name, (time.time() - START) / 3600), flush=True)
            os.makedirs(os.path.join(root, 'runs', '_kaggle_logs'), exist_ok=True)
            with open(os.path.join(root, 'runs', '_kaggle_logs', name + '.log'), 'w') as log:
                rc = subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            print('[%s gpu%d] end %s rc=%d at %.2f h' % (tag, gpu, name, rc, (time.time() - START) / 3600), flush=True)
    ts = [threading.Thread(target=worker, args=(g, q)) for g, q in queues.items()]
    [t.start() for t in ts]; [t.join() for t in ts]
'''

NB1 = [
    ("markdown", "# Laminate pilot: seeds 3 and 4 (GOAL_pilot_fixes.md phase 3)\n\nRuns `scripts/runs_seeds34.txt` (14 runs), one queue per GPU, then writes `runs_seeds34.zip`."),
    ("code", SETUP),
    ("code", "runs = read_runs('runs_seeds34.txt')\nprint(len(runs), 'runs')\nrun_queue(runs, WORK, 'seeds34')\nprint('finished in %.2f h' % ((time.time() - START) / 3600))"),
    ("code", "import shutil\nfor d in sorted(glob.glob(WORK + '/runs/*_s[34]')):\n    print(os.path.basename(d), 'DONE' if os.path.exists(d + '/done.json') else 'NOT FINISHED')\nshutil.make_archive('/kaggle/working/runs_seeds34', 'zip', WORK + '/runs')\nprint('wrote runs_seeds34.zip')"),
]

TUNE = r'''# V0 tune: lr in {1e-4, 3e-4} x {cosine to 1e-5, constant}. Seed 0, same epochs (300) and early stopping (40) as every other model.
# Each setting runs in its own copy of the code with a different config.yaml (configs/v0tune/*.yaml); src/ is identical.
def tune_copy(tag, cfg_file):
    d = '/kaggle/working/tune_' + tag
    if os.path.exists(d):
        shutil.rmtree(d)
    shutil.copytree(os.path.join(WORK, 'src'), d + '/src')
    shutil.copy(cfg_file, d + '/config.yaml')
    os.symlink(os.path.join(WORK, 'data'), d + '/data')
    return d

def run_in_copies(items):
    """items: list of (tag, copy_dir, variant, op, seed); two at a time, one per GPU."""
    queues = {g: items[g::NGPU] for g in range(NGPU)}
    def worker(gpu, q):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        for tag, d, v, op, seed in q:
            cmd = [sys.executable, '-m', 'src.train', '--variant', v, '--op', op, '--seed', str(seed), '--max-hours', '4']
            print('[gpu%d] start %s' % (gpu, tag), flush=True)
            os.makedirs(d + '/runs', exist_ok=True)
            with open(d + '/runs/train.log', 'w') as log:
                rc = subprocess.run(cmd, cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            print('[gpu%d] end %s rc=%d at %.2f h' % (gpu, tag, rc, (time.time() - START) / 3600), flush=True)
    ts = [threading.Thread(target=worker, args=(g, q)) for g, q in queues.items()]
    [t.start() for t in ts]; [t.join() for t in ts]

OUT = '/kaggle/working/tune_runs'
os.makedirs(OUT, exist_ok=True)
copies = {t: tune_copy(t, os.path.join(WORK, 'configs', 'v0tune', t + '.yaml')) for t in 'abcd'}
run_in_copies([(t, copies[t], 'V0', 'full', 0) for t in 'abcd'])
scores = {}
for t in 'abcd':
    src_run = copies[t] + '/runs/V0_full_s0'
    dst = OUT + '/V0tune_' + t
    if os.path.exists(src_run):
        shutil.copytree(src_run, dst)
        if os.path.exists(dst + '/done.json'):
            scores[t] = json.load(open(dst + '/done.json'))['best_val']
print('best validation loss per setting:', scores)
assert scores, 'no tune run finished'
best = min(scores, key=scores.get)
choice = {'chosen': best, 'best_val': scores, 'rule': 'lowest best validation loss, seed 0',
          'settings': {'a': 'lr 1e-4 cosine to 1e-5', 'b': 'lr 1e-4 constant', 'c': 'lr 3e-4 cosine to 1e-5', 'd': 'lr 3e-4 constant'}}
json.dump(choice, open(OUT + '/tune_choice.json', 'w'), indent=1)
print('chosen:', choice)
# the winning seed-0 run is seed 0 of "V0 tuned"; train seeds 1-4 with the same config
items = [('tuned_s%d' % s, copies[best], v, op, s) for v, op, s in read_runs('runs_v0tune.txt')]
run_in_copies(items)
for tag, d, v, op, s in items:
    src_run = d + '/runs/V0_full_s%d' % s
    if os.path.exists(src_run):
        shutil.copytree(src_run, OUT + '/V0tuned_s%d' % s)
'''

NB2 = [
    ("markdown", "# Laminate pilot: h3 ablation seeds and V0 tune (GOAL_pilot_fixes.md phase 3)\n\n1. `runs_ablation.txt`: V2noh hold seeds 1 to 4.\n2. V0 tune (4 runs, seed 0), choose the best by validation loss only.\n3. `runs_v0tune.txt`: the chosen setting for seeds 1 to 4.\n\nWrites `runs_ablation_v0tune.zip`."),
    ("code", SETUP),
    ("code", "runs = read_runs('runs_ablation.txt')\nprint(runs)\nrun_queue(runs, WORK, 'ablation')\nprint('ablation done at %.2f h' % ((time.time() - START) / 3600))"),
    ("code", TUNE),
    ("code", "for d in sorted(glob.glob(WORK + '/runs/V2noh_hold_s*')):\n    shutil.copytree(d, OUT + '/' + os.path.basename(d), dirs_exist_ok=True)\nfor d in sorted(glob.glob(OUT + '/*')):\n    print(os.path.basename(d), 'DONE' if os.path.exists(d + '/done.json') else '-')\nshutil.make_archive('/kaggle/working/runs_ablation_v0tune', 'zip', OUT)\nprint('wrote runs_ablation_v0tune.zip')"),
]


def write_nb(folder, slug, cells):
    folder.mkdir(parents=True, exist_ok=True)
    nb = {"cells": [{"cell_type": t, "metadata": {}, "source": s.splitlines(True),
                     **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (folder / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {"id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "keywords": ["gpu"], "dataset_sources": [f"{OWNER}/laminate-pilot"],
            "kernel_sources": [], "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def code_zip():
    out = KV / "dataset" / "laminate_pilot_kaggle_v2.zip"
    names = ["config.yaml", "requirements.txt", "requirements-extra.txt"]
    names += [f"src/{p.name}" for p in sorted((ROOT / "src").glob("*.py"))]
    names += [f"scripts/{p.name}" for p in sorted((ROOT / "scripts").iterdir()) if p.is_file()]
    names += [f"configs/v0tune/{p.name}" for p in sorted((ROOT / "configs" / "v0tune").glob("*.yaml"))]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(ROOT / n, n)               # forward-slash names
    meta = {"title": "laminate-pilot", "id": f"{OWNER}/laminate-pilot", "licenses": [{"name": "CC0-1.0"}]}
    (KV / "dataset" / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out, len(names)


if __name__ == "__main__":
    write_nb(KV / "seeds34", "laminate-pilot-seeds-3-4", NB1)
    write_nb(KV / "ablation_v0tune", "laminate-pilot-ablation-v0tune", NB2)
    print(code_zip())
