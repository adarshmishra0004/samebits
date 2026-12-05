#!/usr/bin/env bash
# Download one pinned checkpoint and produce the two BF16 references:
#   $GGUF_DIR/<key>-BF16.gguf      (llama.cpp)
#   $MLX_DIR/<key>-bf16/           (mlx-lm)
# Usage: scripts/fetch_and_convert_bf16.sh qwen35-4b
set -euo pipefail
source "$(dirname "$0")/env.sh"
KEY="${1:?model key from configs/models.yaml}"

read -r REPO REV < <("$PY" - "$KEY" <<'EOF'
import sys, yaml, os
m = yaml.safe_load(open(os.path.join(os.environ["SAMEBITS_ROOT"], "configs/models.yaml")))["models"][sys.argv[1]]
print(m["hf_repo"], m["revision"])
EOF
)
SRC="$HF_DIR/${REPO#*/}"

echo "[1/3] download $REPO@$REV -> $SRC"
"$PY" - "$REPO" "$REV" "$SRC" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, rev, dst = sys.argv[1:]
snapshot_download(repo, revision=rev, local_dir=dst)
EOF
echo "$REV" > "$SRC/.samebits_revision"

OUT_GGUF="$GGUF_DIR/$KEY-BF16.gguf"
if [[ ! -f "$OUT_GGUF" ]]; then
  echo "[2/3] GGUF BF16 -> $OUT_GGUF"
  "$PY_CONVERT" "$LLAMA_CPP/convert_hf_to_gguf.py" "$SRC" --outtype bf16 --outfile "$OUT_GGUF"
fi

OUT_MLX="$MLX_DIR/$KEY-bf16"
if [[ ! -d "$OUT_MLX" ]]; then
  echo "[3/3] MLX BF16 -> $OUT_MLX"
  "$PY" -m mlx_lm convert --hf-path "$SRC" --mlx-path "$OUT_MLX" --dtype bfloat16
fi
echo "done: $KEY"
ls -la "$OUT_GGUF" "$OUT_MLX"
