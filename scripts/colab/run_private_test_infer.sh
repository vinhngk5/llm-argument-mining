#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" != "--confirm-freeze" ]]; then
  echo "REFUSED: Running Official Private Test requires explicit --confirm-freeze flag." >&2
  exit 2
fi

GPU_PREF="${2:-T4}"
SESSION="aes-private-final"
PACK_DIR="data/processed/v2/colab_pack"
LOCAL_OUT="outputs/v2/private_test_miner"
mkdir -p "$PACK_DIR" "$LOCAL_OUT"

cleanup() {
  echo "[private-infer] Stopping session ${SESSION}..."
  colab stop -s "$SESSION" >/dev/null 2>&1 || true
}
trap cleanup EXIT

retry_cmd() {
  for i in 1 2 3; do
    if "$@"; then return 0; fi
    sleep 5
  done
  return 1
}

echo "[private-infer] Extracting Official Private Test minimal parquet (5,164 rows)..."
.venv/bin/python - <<'PY'
from pathlib import Path
import pandas as pd

df = pd.read_csv("data/ASAP_2.0-main/ASAP_2_Final_github_test.csv", encoding="utf-8-sig", low_memory=False)
priv = df.loc[df["pubpriv"].astype(str) == "private", ["essay_id", "full_text"]].copy()
assert len(priv) == 5164, f"Expected 5164 Private Test rows, got {len(priv)}"
priv["essay_id"] = priv["essay_id"].astype(str)
priv["full_text"] = priv["full_text"].fillna("").astype(str)
priv.to_parquet(
    Path("data/processed/v2/colab_pack/asap_private_test_min.parquet"),
    index=False,
    compression="zstd",
    compression_level=9,
)
print("Prepared asap_private_test_min.parquet:", len(priv))
PY

colab new -s "$SESSION" --gpu "${GPU_PREF}"
colab install -s "$SESSION" "protobuf>=7.36.1" sentencepiece pyarrow
colab restart-kernel -s "$SESSION"

retry_cmd colab exec -s "$SESSION" --timeout 120 <<'PYEOF'
import os, torch, google.protobuf
from transformers import AutoTokenizer
os.makedirs("/content/work/out_private", exist_ok=True)
os.makedirs("/content/work/chunks", exist_ok=True)
tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base", use_fast=True)
print("Ready:", torch.cuda.get_device_name(0), google.protobuf.__version__, type(tok).__name__)
PYEOF

retry_cmd colab upload -s "$SESSION" "${PACK_DIR}/asap_private_test_min.parquet" "/content/work/asap_private_test_min.parquet"

for FOLD in 0 1 2 3 4; do
  if [[ -f "${LOCAL_OUT}/private_fold${FOLD}_token_agg.parquet" && -f "${LOCAL_OUT}/private_fold${FOLD}_sent_probs.parquet" && -f "${LOCAL_OUT}/private_fold${FOLD}_infer_stats.json" ]]; then
    echo "[private-infer] Fold ${FOLD} outputs already present in ${LOCAL_OUT}; skipping."
    continue
  fi
  CKPT="outputs/v2/miner/fold${FOLD}/fold${FOLD}_best.pt"
  TMP_DIR="${PACK_DIR}/tmp_priv_f${FOLD}"
  rm -rf "$TMP_DIR"
  mkdir -p "$TMP_DIR"
  split -b 8m -d -a 3 "$CKPT" "${TMP_DIR}/fold${FOLD}_best.pt.part"
  for part in $(ls "${TMP_DIR}/fold${FOLD}_best.pt.part"* | sort); do
    retry_cmd colab upload -s "$SESSION" "$part" "/content/work/chunks/$(basename "$part")"
  done
  EXP_SHA=$(sha256sum "$CKPT" | awk '{print $1}')
  retry_cmd colab exec -s "$SESSION" --timeout 120 --env "FOLD=${FOLD}" --env "EXP_SHA=${EXP_SHA}" <<'PYEOF'
import glob, hashlib, os
f = os.environ["FOLD"]
parts = sorted(glob.glob(f"/content/work/chunks/fold{f}_best.pt.part*"))
rpath = f"/content/work/fold{f}_best.pt"
with open(rpath, "wb") as out:
    for p in parts:
        out.write(open(p, "rb").read())
act = hashlib.sha256(open(rpath, "rb").read()).hexdigest()
assert act == os.environ["EXP_SHA"], f"SHA mismatch on fold {f}"
for p in parts:
    os.remove(p)
print(f"Verified fold{f}_best.pt on VM")
PYEOF
  rm -rf "$TMP_DIR"

  colab exec -s "$SESSION" \
    --timeout 0 \
    --env "CONFIRM_FREEZE=YES_LOCKED" \
    --env "FOLD=${FOLD}" \
    --env "CKPT_PATH=/content/work/fold${FOLD}_best.pt" \
    --env "PRIVATE_PARQUET=/content/work/asap_private_test_min.parquet" \
    --env "OUT_DIR=/content/work/out_private" \
    -f scripts/colab/infer_private_test.py

  for fname in \
    "private_fold${FOLD}_token_agg.parquet" \
    "private_fold${FOLD}_sent_probs.parquet" \
    "private_fold${FOLD}_infer_stats.json"
  do
    retry_cmd colab download -s "$SESSION" "/content/work/out_private/${fname}" "${LOCAL_OUT}/${fname}"
  done

  retry_cmd colab exec -s "$SESSION" --timeout 60 --env "FOLD=${FOLD}" <<'PYEOF'
import os
p = f"/content/work/fold{os.environ['FOLD']}_best.pt"
if os.path.exists(p):
    os.remove(p)
PYEOF
done

echo "[private-infer] Completed all 5 folds on Official Private Test -> ${LOCAL_OUT}"
