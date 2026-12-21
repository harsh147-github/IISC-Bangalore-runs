"""Builds explorer.html (self-contained: network weights and solver matrices embedded), then
checks its JavaScript against Python with Node if Node is installed.

    python results/report/make_explorer.py
"""
import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import predict, ritz  # noqa: E402
from src.config import CFG  # noqa: E402
from src.laminate import xi_from_codes  # noqa: E402
from src.train import load_model  # noqa: E402

REP = Path(__file__).resolve().parent


def b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def layers(net):
    return [{"w": b64(m.weight.detach().numpy(), np.float32), "b": b64(m.bias.detach().numpy(), np.float32),
             "ni": m.in_features, "no": m.out_features} for m in net if isinstance(m, torch.nn.Linear)]


def main():
    model = load_model(ROOT / "runs" / "V2_full_s0")
    head = load_model(ROOT / "runs" / "FREQ_full_s0")
    r = ritz.get(CFG["ritz"]["P_ref"])
    loads = {}
    for f in sorted((ROOT / "data").glob("test_*.npz")):
        q = np.load(f)["q"]
        loads[f.stem[5:]] = [b64(q[i, 0], np.float64) for i in (0, 7, 23)]
    data = {
        "f64": {"Linv": b64(model.Linv.numpy(), np.float64), "B_load": b64(r.B_load, np.float64),
                "E_w": b64(r.E_w, np.float64), "E_k": b64(r.E_k, np.float64),
                "Kaff": b64(r.Kaff, np.float64), "M": b64(r.M, np.float64)},
        "net": layers(model.net), "head": layers(head.net), "f_over_h": float(head.f_over_h),
        "ply_t": CFG["material"]["ply_t"], "rho": CFG["material"]["rho"],
        "strength": CFG["strength"], "angles": CFG["angles"],
        "stress_maps": predict.stress_maps(1).tolist(), "loads": loads,
    }
    text = json.dumps(data)
    page = (REP / "explorer_template.html").read_text(encoding="utf-8").replace("__DATA__", text)
    (REP / "explorer.html").write_text(page, encoding="utf-8")
    print(f"explorer.html {len(page) / 1e6:.1f} MB")
    check(model, head, r, page)


def check(model, head, r, page):
    node = shutil.which("node")
    if not node:
        print("node not found: JavaScript not checked")
        return
    codes = np.array([3, 3, 2, 1, 1, 1, 1])
    q = np.load(ROOT / "data" / "test_C_H3.npz")["q"][0, 0]
    s = np.column_stack([xi_from_codes(codes[None]), [0.7]])
    h = np.array([14 * CFG["material"]["ply_t"]])
    w, k = predict.fields(model, q[None], s, h)
    xi = xi_from_codes(codes)
    K = r.K(xi, h[0])
    cr = np.linalg.solve(K, r.B_load @ q)
    py = {"op_w": float(np.abs(w).max()), "ritz_w": float(np.abs(r.E_w @ cr).max()),
          "op_f1": float(predict.frequency(head, s, h)[0]), "ritz_f1": r.f1(xi, h[0], K=K),
          "op_fi": float(predict.peak_failure_index(codes[None], np.array([7]), k)[0])}
    script = page.split("<script>")[1].split("</script>")[0]
    data = page.split('id="data">')[1].split("</script>")[0]
    js = f"""
    globalThis.__DATA = require('fs').readFileSync(0, 'utf8');
    {script}
    const codes = {codes.tolist()}, q = {q.tolist()};
    const a = api.operator(codes, q), b = api.ritz(codes, q);
    const m = v => v.reduce((x, y) => Math.max(x, Math.abs(y)), 0);
    console.log(JSON.stringify({{op_w: m(api.deflection(a.c)), ritz_w: m(api.deflection(b.c)),
      op_f1: a.f1, ritz_f1: b.f1, op_fi: m(api.failureIndex(codes, a.c))}}));
    """
    tmp = REP / "_check.js"
    tmp.write_text(js, encoding="utf-8")
    out = subprocess.run([node, str(tmp)], input=data, capture_output=True, text=True, encoding="utf-8")
    tmp.unlink()
    if out.returncode:
        raise SystemExit(out.stderr[-2000:])
    got = json.loads(out.stdout)
    for key, v in py.items():
        print(f"{key}: python {v:.6g}  browser code {got[key]:.6g}  rel diff {abs(got[key] / v - 1):.1e}")
    assert all(abs(got[k] / v - 1) < 1e-3 for k, v in py.items()), "JavaScript disagrees with Python"


if __name__ == "__main__":
    main()
