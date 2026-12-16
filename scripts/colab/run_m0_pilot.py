"""Setup Ollama on Colab GPU and launch M0 Pilot v2 (50 essays, CoT prompt, 2 workers)."""

from __future__ import annotations

import os
import subprocess
import time
import urllib.request
from pathlib import Path


def main() -> None:
    os.makedirs("/content/work", exist_ok=True)
    out_dir = Path("/content/dacn_outputs/m0_pilot")
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", "/content/llm_aes_bundle.tar.gz", "-C", "/content/work"], check=True)

    print("=== GPU ===")
    subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        check=True,
    )

    subprocess.run(
        "apt-get update -qq && apt-get install -y -qq zstd > /dev/null 2>&1",
        shell=True,
        check=True,
    )
    if subprocess.run(["which", "ollama"], capture_output=True).returncode != 0:
        subprocess.run(
            "curl -fsSL https://ollama.com/install.sh | sh > /tmp/ollama_install.log 2>&1",
            shell=True,
            check=True,
        )
    print("Ollama ready.")

    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:11434"
    env["OLLAMA_KEEP_ALIVE"] = "60m"
    env["OLLAMA_NUM_PARALLEL"] = "2"
    env["OLLAMA_FLASH_ATTENTION"] = "1"
    log_f = open("/tmp/ollama.log", "w")
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )

    for _ in range(30):
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(1)

    print("Pulling qwen2.5:7b-instruct...")
    subprocess.run(["ollama", "pull", "qwen2.5:7b-instruct"], check=True)
    print("Pull complete. Launching M0_pilot50_cot (limit=50, workers=2) in background...")

    run_env = os.environ.copy()
    run_env["PYTHONPATH"] = "/content/work/src"
    run_env["LLM_AES_DATA_DIR"] = "/content/work/data/processed"
    run_env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        "python3",
        "-m",
        "llm_aes.eval.run_benchmark",
        "--eval-file",
        "/content/work/outputs/eval_sets/eval_aes_public_300.jsonl",
        "--system",
        "M0_pilot50_cot",
        "--pipeline",
        "pure_llm_2step",
        "--base-url",
        "http://127.0.0.1:11434/v1",
        "--model",
        "qwen2.5:7b-instruct",
        "--limit",
        "50",
        "--workers",
        "2",
        "--out-dir",
        str(out_dir),
    ]
    m0_log = open(out_dir / "m0_pilot.log", "w")
    proc = subprocess.Popen(
        cmd,
        stdout=m0_log,
        stderr=subprocess.STDOUT,
        env=run_env,
        start_new_session=True,
    )
    (out_dir / "m0_pilot.pid").write_text(str(proc.pid))
    time.sleep(5)
    print(f"Launched M0_pilot50_cot PID={proc.pid}, poll={proc.poll()}")


if __name__ == "__main__":
    main()
