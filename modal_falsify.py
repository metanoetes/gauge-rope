"""Parallel Modal runner for `gauge-rope` synthetic falsification & moat benchmarks.

Fans out every `(task, arm, seed)` job onto its own Modal container (`gpu="T4"` by default,
or `--device cpu` with `cpu=2.0`) so 15-24 full-budget 1,500-step runs complete in ~30-60s wall time
for ~$0.05-$0.15 total.

Usage:
  modal run modal_falsify.py --tasks a5_mqar_joint --arms standard_rope,paper1_so2_helical,so4_qk_only,so3_globe_qkv,graded_so2_so3_cay2 --out results/gate_b_a5_mqar_3seed.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

_SIBLING_MODAL = _REPO_DIR.parent / "state-gated-rope" / ".modal.toml"
if "MODAL_CONFIG_PATH" not in os.environ and _SIBLING_MODAL.exists():
    os.environ["MODAL_CONFIG_PATH"] = str(_SIBLING_MODAL)

import modal

app = modal.App("gauge-rope-falsify")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.4.0", "numpy")
    .add_local_python_source("gauge_rope")
    .add_local_file(str(_REPO_DIR / "run_falsification.py"), "/root/run_falsification.py")
)


@app.function(image=image, gpu="T4", timeout=1200)
def run_job_gpu(job: Tuple[Any, ...]) -> Dict[str, Any]:
    import sys

    sys.path.insert(0, "/root")
    import run_falsification as rf

    return rf.train_and_eval_job(job)


@app.function(image=image, cpu=2.0, timeout=1200)
def run_job_cpu(job: Tuple[Any, ...]) -> Dict[str, Any]:
    import sys

    sys.path.insert(0, "/root")
    import run_falsification as rf

    return rf.train_and_eval_job(job)


@app.local_entrypoint()
def main(
    tasks: str = "a5_mqar_joint",
    arms: str = "standard_rope,paper1_so2_helical,so4_qk_only,so3_globe_qkv,graded_so2_so3_cay2",
    seeds: str = "0,1,2",
    steps: int = 1500,
    batch_size: int = 64,
    n_eval: int = 1024,
    d_model: int = 64,
    n_layers: int = 2,
    device: str = "cuda",
    out: str = "results/gate_b_a5_mqar_3seed.json",
) -> None:
    import run_falsification as rf

    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    arm_list = [a.strip() for a in arms.split(",") if a.strip()]
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]

    jobs = [
        (task, arm, seed, steps, batch_size, device, n_eval, d_model, n_layers)
        for task in task_list
        for arm in arm_list
        for seed in seed_list
    ]
    print(
        f"[Modal] Fanning out {len(jobs)} parallel jobs on {device.upper()} "
        f"(tasks={task_list}, arms={arm_list}, seeds={seed_list}, steps={steps}, d={d_model}, L={n_layers})",
        flush=True,
    )
    t0 = time.time()
    fn = run_job_gpu if device.startswith("cuda") else run_job_cpu
    runs: List[Dict[str, Any]] = list(fn.map(jobs))
    total_sec = round(time.time() - t0, 2)

    payload = {
        "config": {
            "tasks": task_list,
            "arms": arm_list,
            "seeds": seed_list,
            "steps": steps,
            "batch_size": batch_size,
            "n_eval": n_eval,
            "d_model": d_model,
            "n_layers": n_layers,
            "device": f"modal-{device}",
            "out": out,
        },
        "total_wall_sec": total_sec,
        "summary": rf.aggregate_results(runs),
        "runs": runs,
    }
    out_path = _REPO_DIR / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n[Modal] Saved {len(runs)} runs in {total_sec:.1f}s -> {out_path}", flush=True)
    print(json.dumps(payload["summary"], indent=2))
