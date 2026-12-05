# Source this file: `source scripts/env.sh`
# Paths shared by every script. Model weights live OUTSIDE the repo.
SAMEBITS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export SAMEBITS_ROOT
export MODELS_DIR="${MODELS_DIR:-$HOME/llm-models/samebits}"
export HF_DIR="$MODELS_DIR/hf"          # original BF16 safetensors (pinned revisions)
export GGUF_DIR="$MODELS_DIR/gguf"      # llama.cpp files
export MLX_DIR="$MODELS_DIR/mlx"        # mlx-lm folders
export LLAMA_CPP="$SAMEBITS_ROOT/third_party/llama.cpp"
export LLAMA_BIN="$LLAMA_CPP/build/bin"
export PY="$SAMEBITS_ROOT/.venv/bin/python"            # proxy, MLX, tests
export PY_CONVERT="$SAMEBITS_ROOT/.venv-convert/bin/python"  # llama.cpp converter (transformers 4.57 pin)
mkdir -p "$HF_DIR" "$GGUF_DIR" "$MLX_DIR"
