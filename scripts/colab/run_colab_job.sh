#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-step2}"
FOLDS_STR="${2:-0}"
GPU_PREF="${3:-T4}"
PRETRAIN_LOCAL="${4:-}"
TAG=$(echo "$FOLDS_STR" | tr ' ' '-')
SESSION="aes-${MODE}-f${TAG}"
DATA_DIR="data/processed/v2"
PACK_DIR="${DATA_DIR}/colab_pack"

mkdir -p "$PACK_DIR"

cleanup() {
  echo "[colab-job] Stopping session ${SESSION}..."
  colab stop -s "$SESSION" >/dev/null 2>&1 || true
}
trap cleanup EXIT

retry_cmd() {
  local tries=3
  local delay=5
  for i in $(seq 1 $tries); do
    if "$@"; then
      return 0
    fi
    echo "[colab-job] Attempt ${i}/${tries} failed: $* (retrying in ${delay}s)" >&2
    sleep "$delay"
  done
  return 1
}

upload_chunked_file() {
  local local_file="$1"
  local remote_path="$2"
  local chunk_mb="${3:-3}"
  local fsize
  fsize=$(stat -c%s "$local_file")
  local limit_bytes=$((chunk_mb * 1024 * 1024))
  local bname
  bname=$(basename "$remote_path")

  if (( fsize <= limit_bytes )); then
    retry_cmd colab upload -s "$SESSION" "$local_file" "$remote_path"
    return 0
  fi

  local tmp_chunks="${PACK_DIR}/tmp_upload_${bname}"
  rm -rf "$tmp_chunks"
  mkdir -p "$tmp_chunks"
  split -b "${chunk_mb}m" -d -a 3 "$local_file" "${tmp_chunks}/${bname}.part"
  for part in $(ls "${tmp_chunks}/${bname}.part"* | sort); do
    retry_cmd colab upload -s "$SESSION" "$part" "/content/work/chunks/$(basename "$part")"
  done
  local local_sha
  local_sha=$(sha256sum "$local_file" | awk '{print $1}')
  retry_cmd colab exec -s "$SESSION" --timeout 120 --env "BNAME=${bname}" --env "REMOTE_PATH=${remote_path}" --env "EXP_SHA=${local_sha}" <<'PYEOF'
import glob, hashlib, os
bname = os.environ["BNAME"]
rpath = os.environ["REMOTE_PATH"]
exp_sha = os.environ["EXP_SHA"]
parts = sorted(glob.glob(f"/content/work/chunks/{bname}.part*"))
with open(rpath, "wb") as out:
    for p in parts:
        out.write(open(p, "rb").read())
act_sha = hashlib.sha256(open(rpath, "rb").read()).hexdigest()
assert act_sha == exp_sha, f"Upload SHA mismatch for {bname}: {act_sha} != {exp_sha}"
print(f"Uploaded & verified {rpath} ({len(parts)} chunks, sha256={act_sha})")
PYEOF
  rm -rf "$tmp_chunks"
}

download_chunked_ckpt() {
  local remote_ckpt="$1"
  local local_dir="$2"
  local ckpt_name
  ckpt_name=$(basename "$remote_ckpt")
  local sha_name="${ckpt_name%.pt}.sha256"
  local remote_dir
  remote_dir=$(dirname "$remote_ckpt")

  colab exec -s "$SESSION" --timeout 0 --env "REMOTE_CKPT=${remote_ckpt}" --env "SHA_NAME=${sha_name}" <<'PYEOF'
import hashlib, math, os, shutil
ckpt = os.environ["REMOTE_CKPT"]
sha_name = os.environ["SHA_NAME"]
out_dir = os.path.dirname(ckpt)
with open(ckpt, "rb") as f:
    data = f.read()
sha = hashlib.sha256(data).hexdigest()
with open(os.path.join(out_dir, sha_name), "w") as f:
    f.write(sha)
cdir = os.path.join(out_dir, "ckpt_chunks")
if os.path.exists(cdir):
    shutil.rmtree(cdir)
os.makedirs(cdir, exist_ok=True)
cs = 25 * 1024 * 1024
n = math.ceil(len(data) / cs)
for i in range(n):
    with open(f"{cdir}/part_{i:03d}", "wb") as f:
        f.write(data[i * cs : (i + 1) * cs])
print(f"Split {ckpt} ({len(data)} bytes) into {n} chunks, sha256={sha}")
PYEOF

  retry_cmd colab download -s "$SESSION" "${remote_dir}/${sha_name}" "${local_dir}/${sha_name}"
  local n_chunks
  n_chunks=$(colab exec -s "$SESSION" --timeout 0 --env "CDIR=${remote_dir}/ckpt_chunks" <<'PYEOF' | tail -n 1 | tr -d '[:space:]'
import glob, os
print(len(glob.glob(os.path.join(os.environ["CDIR"], "part_*"))))
PYEOF
)
  rm -rf "${local_dir}/ckpt_chunks"
  mkdir -p "${local_dir}/ckpt_chunks"
  for i in $(seq 0 $((n_chunks - 1))); do
    local idx
    idx=$(printf "%03d" "$i")
    retry_cmd colab download -s "$SESSION" "${remote_dir}/ckpt_chunks/part_${idx}" "${local_dir}/ckpt_chunks/part_${idx}"
  done

  .venv/bin/python - <<PY
import glob, hashlib
from pathlib import Path
out_dir = Path("${local_dir}")
parts = sorted(glob.glob(str(out_dir / "ckpt_chunks" / "part_*")))
ckpt_out = out_dir / "${ckpt_name}"
with ckpt_out.open("wb") as f:
    for p in parts:
        f.write(Path(p).read_bytes())
expected = (out_dir / "${sha_name}").read_text().strip()
actual = hashlib.sha256(ckpt_out.read_bytes()).hexdigest()
assert expected == actual, f"SHA256 mismatch: {expected} != {actual}"
print(f"Verified ${ckpt_name} ({ckpt_out.stat().st_size / (1024**2):.1f} MB), sha256={actual}")
PY
  rm -rf "${local_dir}/ckpt_chunks"
}

echo "[colab-job] Ensuring minimal ZSTD parquets exist in ${PACK_DIR}..."
.venv/bin/python - <<PY
from pathlib import Path
import pandas as pd
data_dir = Path("${DATA_DIR}")
pack_dir = Path("${PACK_DIR}")
pack_dir.mkdir(parents=True, exist_ok=True)
if not (pack_dir / "asap_train_min.parquet").exists():
    pd.read_parquet(data_dir / "asap_train_folds.parquet", columns=["essay_id", "fold", "full_text"]).to_parquet(
        pack_dir / "asap_train_min.parquet", index=False, compression="zstd", compression_level=9
    )
if not (pack_dir / "asap_val_min.parquet").exists():
    pd.read_parquet(data_dir / "asap_public_val.parquet", columns=["essay_id", "full_text"]).to_parquet(
        pack_dir / "asap_val_min.parquet", index=False, compression="zstd", compression_level=9
    )
if not (pack_dir / "persuade_spans_min.parquet").exists():
    pd.read_parquet(data_dir / "persuade_train_spans.parquet", columns=["essay_id", "fold", "spans_json"]).to_parquet(
        pack_dir / "persuade_spans_min.parquet", index=False, compression="zstd", compression_level=9
    )
PY

if [[ "${SKIP_SETUP:-0}" != "1" ]]; then
  echo "[colab-job] Provisioning Colab --gpu ${GPU_PREF} VM for ${SESSION}..."
  colab new -s "$SESSION" --gpu "${GPU_PREF}"

  echo "[colab-job] Installing protobuf>=7.36.1, sentencepiece, pyarrow & restarting kernel..."
  colab install -s "$SESSION" "protobuf>=7.36.1" sentencepiece pyarrow
  colab restart-kernel -s "$SESSION"

  echo "[colab-job] Verifying GPU, protobuf, and DeBERTa-v3-base fast tokenizer..."
  retry_cmd colab exec -s "$SESSION" --timeout 120 <<'PYEOF'
import torch, google.protobuf
from transformers import AutoTokenizer
print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.get_device_name(0), "protobuf:", google.protobuf.__version__)
tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base", use_fast=True)
out = tok("Hello world.", return_offsets_mapping=True)
print("Tokenizer OK:", type(tok).__name__, len(out["offset_mapping"]))
PYEOF

  retry_cmd colab exec -s "$SESSION" --timeout 120 <<'PYEOF'
import os
for d in ["/content/work/out", "/content/work/chunks"]:
    os.makedirs(d, exist_ok=True)
PYEOF

  for fname in asap_train_min.parquet asap_val_min.parquet persuade_spans_min.parquet; do
    upload_chunked_file "${PACK_DIR}/${fname}" "/content/work/${fname}" 3
  done

  REMOTE_PRETRAIN=""
  if [[ -n "$PRETRAIN_LOCAL" ]]; then
    echo "[colab-job] Uploading pretrain checkpoint ${PRETRAIN_LOCAL} in 8MB chunks..."
    upload_chunked_file "$PRETRAIN_LOCAL" "/content/work/stage1_independent.pt" 8
    REMOTE_PRETRAIN="/content/work/stage1_independent.pt"
  fi
else
  echo "[colab-job] Reusing prepared session ${SESSION}..."
  REMOTE_PRETRAIN=""
  if [[ -n "$PRETRAIN_LOCAL" ]]; then
    REMOTE_PRETRAIN="/content/work/stage1_independent.pt"
  fi
fi

for FOLD in $FOLDS_STR; do
  LOCAL_OUT="outputs/v2/miner/fold${FOLD}"
  REMOTE_OUT="/content/work/out_f${FOLD}"
  mkdir -p "$LOCAL_OUT"
  retry_cmd colab exec -s "$SESSION" --timeout 120 --env "ROUT=${REMOTE_OUT}" <<'PYEOF'
import os
os.makedirs(os.environ["ROUT"], exist_ok=True)
PYEOF

  echo "[colab-job] === Training & Inferring FOLD=${FOLD} (pretrain=${REMOTE_PRETRAIN:-none}) ==="
  colab exec -s "$SESSION" \
    --timeout 0 \
    --env "STAGE1_PRETRAIN=0" \
    --env "FOLD=${FOLD}" \
    --env "EPOCHS=3" \
    --env "PRETRAIN_CKPT=${REMOTE_PRETRAIN}" \
    --env "DATA_DIR=/content/work" \
    --env "OUT_DIR=${REMOTE_OUT}" \
    -f scripts/colab/train_span_miner.py

  echo "[colab-job] Downloading Fold ${FOLD} outputs + fold${FOLD}_best.pt immediately..."
  for fname in \
    "fold${FOLD}_metrics.json" \
    "fold${FOLD}_oof_token_agg.parquet" \
    "fold${FOLD}_oof_sent_probs.parquet" \
    "fold${FOLD}_val_token_agg.parquet" \
    "fold${FOLD}_val_sent_probs.parquet"
  do
    retry_cmd colab download -s "$SESSION" "${REMOTE_OUT}/${fname}" "${LOCAL_OUT}/${fname}"
  done
  download_chunked_ckpt "${REMOTE_OUT}/fold${FOLD}_best.pt" "${LOCAL_OUT}"
done

echo "[colab-job] All requested folds ($FOLDS_STR) completed and verified!"
