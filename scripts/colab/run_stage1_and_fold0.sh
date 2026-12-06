#!/usr/bin/env bash
set -euo pipefail

GPU_PREF="${1:-T4}"
SESSION="aes-stage1-f0"
DATA_DIR="data/processed/v2"
PACK_DIR="${DATA_DIR}/colab_pack"
S1_LOCAL="outputs/v2/miner/stage1"
F0_LOCAL="outputs/v2/miner/fold0_stage1"

mkdir -p "$PACK_DIR" "$S1_LOCAL" "$F0_LOCAL"

cleanup() {
  echo "[stage1-f0] Stopping session ${SESSION}..."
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
    echo "[stage1-f0] Attempt ${i}/${tries} failed: $* (retrying in ${delay}s)" >&2
    sleep "$delay"
  done
  return 1
}

download_chunked_ckpt() {
  local remote_ckpt="$1"
  local local_dir="$2"
  local ckpt_name
  ckpt_name=$(basename "$remote_ckpt")
  local sha_name="${ckpt_name%.pt}.sha256"

  echo "[stage1-f0] Splitting ${remote_ckpt} into 25MB chunks..."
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

  local remote_dir
  remote_dir=$(dirname "$remote_ckpt")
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
assert expected == actual, f"SHA256 mismatch for ${ckpt_name}: {expected} != {actual}"
print(f"Verified ${ckpt_name} ({ckpt_out.stat().st_size / (1024**2):.1f} MB), sha256={actual}")
PY
  rm -rf "${local_dir}/ckpt_chunks"
}

echo "[stage1-f0] Building 4 minimal ZSTD parquets in ${PACK_DIR}..."
.venv/bin/python - <<PY
from pathlib import Path
import pandas as pd

data_dir = Path("${DATA_DIR}")
pack_dir = Path("${PACK_DIR}")
pack_dir.mkdir(parents=True, exist_ok=True)

pd.read_parquet(data_dir / "asap_train_folds.parquet", columns=["essay_id", "fold", "full_text"]).to_parquet(
    pack_dir / "asap_train_min.parquet", index=False, compression="zstd", compression_level=9
)
pd.read_parquet(data_dir / "asap_public_val.parquet", columns=["essay_id", "full_text"]).to_parquet(
    pack_dir / "asap_val_min.parquet", index=False, compression="zstd", compression_level=9
)
pd.read_parquet(data_dir / "persuade_train_spans.parquet", columns=["essay_id", "fold", "spans_json"]).to_parquet(
    pack_dir / "persuade_spans_min.parquet", index=False, compression="zstd", compression_level=9
)
pd.read_parquet(data_dir / "persuade_independent_spans.parquet", columns=["persuade_id", "full_text", "spans_json"]).to_parquet(
    pack_dir / "persuade_indep_min.parquet", index=False, compression="zstd", compression_level=9
)
PY
ls -lh "$PACK_DIR"

echo "[stage1-f0] Provisioning Colab --gpu ${GPU_PREF} VM for ${SESSION}..."
colab new -s "$SESSION" --gpu "${GPU_PREF}"

echo "[stage1-f0] Installing protobuf>=7.36.1, sentencepiece, pyarrow & restarting kernel..."
colab install -s "$SESSION" "protobuf>=7.36.1" sentencepiece pyarrow
colab restart-kernel -s "$SESSION"

echo "[stage1-f0] Verifying GPU, protobuf, and DeBERTa-v3-base fast tokenizer..."
colab exec -s "$SESSION" --timeout 0 <<'PYEOF'
import torch, google.protobuf
from transformers import AutoTokenizer
print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.get_device_name(0), "protobuf:", google.protobuf.__version__)
tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base", use_fast=True)
out = tok("Hello world.", return_offsets_mapping=True)
print("Tokenizer OK:", type(tok).__name__, len(out["offset_mapping"]))
PYEOF

echo "[stage1-f0] Uploading 4 minimal parquets in <=3MB chunks..."
colab exec -s "$SESSION" --timeout 0 <<'PYEOF'
import os
for d in ["/content/work/out_s1", "/content/work/out_f0_s1", "/content/work/chunks"]:
    os.makedirs(d, exist_ok=True)
PYEOF

rm -rf "${PACK_DIR}/chunks"
mkdir -p "${PACK_DIR}/chunks"
for fname in asap_train_min.parquet asap_val_min.parquet persuade_spans_min.parquet persuade_indep_min.parquet; do
  fsize=$(stat -c%s "${PACK_DIR}/${fname}")
  if (( fsize <= 3145728 )); then
    retry_cmd colab upload -s "$SESSION" "${PACK_DIR}/${fname}" "/content/work/${fname}"
  else
    split -b 3m -d -a 3 "${PACK_DIR}/${fname}" "${PACK_DIR}/chunks/${fname}.part"
    for part in $(ls "${PACK_DIR}/chunks/${fname}.part"* | sort); do
      retry_cmd colab upload -s "$SESSION" "$part" "/content/work/chunks/$(basename "$part")"
    done
    colab exec -s "$SESSION" --timeout 0 --env "FNAME=${fname}" <<'PYEOF'
import glob, os
fn = os.environ["FNAME"]
parts = sorted(glob.glob(f"/content/work/chunks/{fn}.part*"))
with open(f"/content/work/{fn}", "wb") as out:
    for p in parts:
        out.write(open(p, "rb").read())
print(f"Reassembled {fn}: {len(parts)} chunks")
PYEOF
  fi
done
rm -rf "${PACK_DIR}/chunks"

echo "[stage1-f0] === Phase A: Stage-1 Pretrain on 13,121 Independent essays (2 epochs) ==="
colab exec -s "$SESSION" \
  --timeout 0 \
  --env "STAGE1_PRETRAIN=1" \
  --env "EPOCHS=2" \
  --env "DATA_DIR=/content/work" \
  --env "OUT_DIR=/content/work/out_s1" \
  -f scripts/colab/train_span_miner.py

retry_cmd colab download -s "$SESSION" "/content/work/out_s1/stage1_metrics.json" "${S1_LOCAL}/stage1_metrics.json"
download_chunked_ckpt "/content/work/out_s1/stage1_independent.pt" "${S1_LOCAL}"

echo "[stage1-f0] === Phase B: Fold 0 Warm-Start from Stage-1 (3 epochs) ==="
colab exec -s "$SESSION" \
  --timeout 0 \
  --env "STAGE1_PRETRAIN=0" \
  --env "FOLD=0" \
  --env "EPOCHS=3" \
  --env "PRETRAIN_CKPT=/content/work/out_s1/stage1_independent.pt" \
  --env "DATA_DIR=/content/work" \
  --env "OUT_DIR=/content/work/out_f0_s1" \
  -f scripts/colab/train_span_miner.py

for fname in \
  "fold0_metrics.json" \
  "fold0_oof_token_agg.parquet" \
  "fold0_oof_sent_probs.parquet" \
  "fold0_val_token_agg.parquet" \
  "fold0_val_sent_probs.parquet"
do
  retry_cmd colab download -s "$SESSION" "/content/work/out_f0_s1/${fname}" "${F0_LOCAL}/${fname}"
done
download_chunked_ckpt "/content/work/out_f0_s1/fold0_best.pt" "${F0_LOCAL}"

echo "[stage1-f0] Complete! Stage-1 saved to ${S1_LOCAL}, Fold 0 saved to ${F0_LOCAL}."
