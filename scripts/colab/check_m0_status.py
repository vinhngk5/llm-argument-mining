"""Check status of M0 Pilot v2 (50 essays) job on Colab VM."""

import os
from pathlib import Path

out_dir = Path("/content/dacn_outputs/m0_pilot")
pid_path = out_dir / "m0_pilot.pid"
log_path = out_dir / "m0_pilot.log"
pred_path = out_dir / "preds_M0_pilot50_cot.jsonl"
sum_path = out_dir / "summary_M0_pilot50_cot.json"

pid = int(pid_path.read_text().strip()) if pid_path.exists() else None
alive = False
if pid is not None:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False

n_preds = sum(1 for _ in pred_path.open()) if pred_path.exists() else 0
print(f"PID={pid} alive={alive} preds={n_preds}/50 summary_exists={sum_path.exists()}")
if log_path.exists():
    lines = log_path.read_text(errors="replace").splitlines()
    print("--- LOG TAIL ---")
    print("\n".join(lines[-15:]))
if sum_path.exists():
    print("--- SUMMARY ---")
    print(sum_path.read_text())
