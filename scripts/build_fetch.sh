#!/usr/bin/env bash
# Approved downloads only (CLAUDE.md rule 1). Pinned revisions, logged to artifacts/build.log.
#   scripts/build_fetch.sh tulu              one shard of allenai/tulu-3-sft-mixture (361 MB)
#   scripts/build_fetch.sh model <key>       a pinned base checkpoint from configs/models.yaml (key: qwen35-2b | qwen35-9b)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/build_common.sh"

TULU_REPO="allenai/tulu-3-sft-mixture"
TULU_REV="b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"
TULU_FILE="data/train-00000-of-00006.parquet"
TULU_BYTES=361046463

case "${1:?tulu | model <key>}" in
  tulu)
    run_logged "download tulu shard" "$PY" - "$TULU_REPO" "$TULU_REV" "$TULU_FILE" "$HF_DIR/tulu-3-sft-mixture" "$TULU_BYTES" <<'PYEOF'
import os, sys
from huggingface_hub import hf_hub_download
repo, rev, fn, dst, nbytes = sys.argv[1:]
p = hf_hub_download(repo, fn, repo_type="dataset", revision=rev, local_dir=dst)
got = os.path.getsize(p)
assert got == int(nbytes), f"size mismatch: got {got}, expected {nbytes}"
print(p, got)
PYEOF
    echo "$TULU_REV" > "$HF_DIR/tulu-3-sft-mixture/.samebits_revision"
    ;;
  model)
    KEY="${2:?model key}"
    case "$KEY" in qwen35-2b|qwen35-9b) ;; *) echo "only qwen35-2b and qwen35-9b are approved here" >&2; exit 2;; esac
    read -r REPO REV < <("$PY" - "$KEY" <<'PYEOF'
import sys, yaml, os
m = yaml.safe_load(open(os.path.join(os.environ["SAMEBITS_ROOT"], "configs/models.yaml")))["models"][sys.argv[1]]
print(m["hf_repo"], m["revision"])
PYEOF
)
    SRC="$HF_DIR/${REPO#*/}"
    need_disk_gb 60
    run_logged "download $REPO@$REV" "$PY" - "$REPO" "$REV" "$SRC" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
repo, rev, dst = sys.argv[1:]
snapshot_download(repo, revision=rev, local_dir=dst)
PYEOF
    echo "$REV" > "$SRC/.samebits_revision"
    ;;
  *) echo "usage: $0 tulu | model <key>" >&2; exit 2;;
esac
