"""The constants of the mechanism test (PREREGISTRATION Decision 17). Fixed before any quant is replayed."""
from __future__ import annotations

STUDY_SEED = 20261202          # analysis streams (same as Decision 16)

# ------------------------------------------------------------------ distributions
TOP_M = 256                    # entries (token id, logprob) each runtime reports per position
TOP_K = 64                     # KL support: the reference's TOP_K tokens, plus one "rest" outcome
PROB_EPS = 1e-7                # lower clip of the two "rest" masses (float32 resolution of a probability sum)
Q_FLOOR = 1e-30                # lower clip of a single quant probability (an fp32 underflow must not give KL = inf)

# ------------------------------------------------------------------ token classes
CLASSES = ("opener", "name", "value", "scaffold", "prose", "reply_start", "stop", "other")
DECISION = ("opener", "name", "value")
PROSE = "prose"

# ------------------------------------------------------------------ margin control
MARGIN_EDGES = (0.25, 1.0, 2.0, 4.0, 8.0)   # nats: [0,.25) [.25,1) [1,2) [2,4) [4,8) [8,inf)
MIN_PROSE_PER_BIN = 30                       # a bin with fewer prose positions is merged into its lower neighbour

# ------------------------------------------------------------------ trajectories
BENCHES = {"qwen35-2b": ("bfcl", "tau2"), "qwen35-4b": ("bfcl", "tau2"), "qwen35-9b": ("bfcl",)}
REFERENCES = {                 # size -> runtime -> the reference config whose seed-0 trajectories are replayed
    "qwen35-2b": {"gguf": "qwen35-2b/gguf/BF16", "mlx": "qwen35-2b/mlx/bf16"},
    "qwen35-4b": {"gguf": "qwen35-4b/gguf/BF16", "mlx": "qwen35-4b/mlx/bf16"},
    "qwen35-9b": {"gguf": "qwen35-9b/gguf/Q8_0", "mlx": "qwen35-9b/mlx/8bit"},
}
MATCHED = {size: {"gguf": f"{size}/gguf/Q4_K_M", "mlx": f"{size}/mlx/4bit-gs32"} for size in REFERENCES}
CALIBRATED = {size: {"gguf": f"{size}/gguf/Q4_K_M-imat", "mlx": f"{size}/mlx/dwq-4bit-gs32"}
              for size in ("qwen35-2b", "qwen35-4b")}
SUBSET_SEED = 3                # item subset and reference assignment (nf halves used seed 1, pilot lists seed 2)
SUBSET_DENOMINATOR = 4         # ceil(n / 4) items of every stratum

# ------------------------------------------------------------------ the frozen item subset (sha256 as Decision 17 writes them)
ITEMS_SHA256 = {"bfcl": "38bf56a1a211786c8140e3a4ff3c33f9e914f97776cca51e3da41903e408a0b7",
                "tau2": "ac0cbae7c34b1f8c197e2305ca6b35549cc30a06370558fb328356a5548ba743"}
SIZE_LABEL = {"qwen35-2b": "2B", "qwen35-4b": "4B", "qwen35-9b": "9B"}      # as samebits.analysis writes sizes
PLACEBO_SIZES = ("qwen35-2b", "qwen35-4b")     # reference vs reference; the 9B borrows these floors

# ------------------------------------------------------------------ the scoring-route check (Decision 17)
CACHE_TOL = 1e-3               # logprobs, the scoring route vs an uninterrupted greedy generation
CACHE_LONGEST_CALLS = 3        # the calls with the most targets (long chains of one-token steps) ...
CACHE_EPISODE_CALLS = 3        # ... and the first calls of the episode with the most calls (reuse across calls)
CACHE_DEPTH = 128              # tokens generated per sampled call (and then forced)
CACHE_PROBES = 4               # of those, compared: the first, two inner ones, the last (3 + 3 calls: <= 24 positions)

# ------------------------------------------------------------------ MLX passes
MLX_STEP_CHUNK = 1             # primary route: the reply forced one token at a time, as it was generated
MLX_BATCH_CHUNK = 256          # fallback route: one batched pass per call

# ------------------------------------------------------------------ the full-prefill fallback scope (scope.py)
FALLBACK_SEED = 4                      # (nf halves 1, pilot lists 2, mechanism subset 3)
FALLBACK_DECISION_PER_EPISODE = 24     # decision positions drawn from each episode
FALLBACK_REPLY_PER_EPISODE = 4         # call-or-answer positions drawn from each episode (secondary)
FALLBACK_PROSE_PER_SIZE = 1500         # prose positions drawn from each size's whole set (g(b) stays token-weighted)
BUDGET_HOURS = 24.0                    # matched pair, every size, both runtimes
