"""The study design as the analysis needs it: config ids, references, matched pairs, benchmarks per size.

Source: PREREGISTRATION §2-3, Decisions 7-10 and 16, and ``configs/study.yaml``. These are constants of the
pre-registration, so the analysis does not read a run spec; a test checks them against ``configs/study.yaml``.
"""
from __future__ import annotations

STUDY_SEED = 20261202
MAIN_SEED = 0          # run_seed of every estimate
NF_SEED = 1            # run_seed of the noise-floor reruns (and of the references' tau2 pass^2)

SIZES = ("2B", "4B", "9B")
MODEL = {"2B": "qwen35-2b", "4B": "qwen35-4b", "9B": "qwen35-9b"}
SIZE_OF = {model: size for size, model in MODEL.items()}
RUNTIMES = ("gguf", "mlx")
BENCHES = ("bfcl", "tau2", "statecarry")
SIZE_BENCHES = {"2B": ("bfcl", "tau2", "statecarry"), "4B": ("bfcl", "tau2", "statecarry"), "9B": ("bfcl", "statecarry")}

# references: BF16 for the 2B and 4B, the 8-bit files for the 9B; always compared within the same runtime
REFERENCE = {"2B": {"gguf": "BF16", "mlx": "bf16"}, "4B": {"gguf": "BF16", "mlx": "bf16"},
             "9B": {"gguf": "Q8_0", "mlx": "8bit"}}
MATCHED = {"gguf": "Q4_K_M", "mlx": "4bit-gs32"}                 # H1, H4, H5 (Decision 7)
DEFAULT_RECIPE = {"gguf": "Q4_K_M", "mlx": "4bit-gs64"}          # secondary
CALIBRATED = {"gguf": "Q4_K_M-imat", "mlx": "dwq-4bit-gs32"}     # H2 (Decision 8)
SECOND_PAIR = {"gguf": "IQ4_XS-imat", "mlx": "mixed_4_6"}        # secondary
FP32HEAD_SIZE, FP32HEAD, FP32HEAD_BASE = "4B", "4bit-gs64-fp32head", "4bit-gs64"   # MLX only (Decision 5)

NF_SIZES = ("2B", "4B")                  # the noise-floor reruns; the 9B borrows their floors
H1_MIN_BENCHES = 2                       # H1 holds for a size if supported on >= 2 of its benchmarks
H1_MIN_SIZES = 2                         # the headline says "supported" if H1 holds at >= 2 sizes
# H1 robustness: the 4B bit-width curves. Every uncalibrated 4B config of each format in tiers T1-T3, references
# included (imatrix, DWQ and fp32-head are excluded), on the benchmarks all three tiers run.
CURVE_SIZE = "4B"
CURVE_BENCHES = ("bfcl", "statecarry")
CURVE_POINTS = {"gguf": ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "BF16"),
                "mlx": ("3bit-gs64", "mxfp4", "4bit-gs64", "mixed_4_6", "4bit-gs32", "5bit", "6bit", "8bit", "bf16")}
CURVE_STEP_BPW = 0.25
COST_BUCKETS = ("4k", "32k")             # speed is also reported at these StateCarry context lengths

H2_SIZES = ("2B", "4B")
H2_BENCHES = ("bfcl", "statecarry")
H0_SIZES = ("2B", "4B")
H4_DROPPED_BUCKET = "4k"                 # Decision 19: 4k differs in layout too, so H4 is also reported without it
H5_BENCHES = ("bfcl", "statecarry")      # what every size shares ...
BUCKET_TOKENS = {"4k": 4000, "8k": 8000, "16k": 16000, "32k": 32000, "64k": 64000}   # configs/benchmarks.yaml
H5_BUCKETS = ("4k", "8k", "16k", "32k")  # ... and, of StateCarry, these buckets
HOLM_FAMILY = 12
ALPHA = 0.05


def config_id(size: str, runtime: str, quant: str) -> str:
    return f"{MODEL[size]}/{runtime}/{quant}"


def parse_config_id(cid: str) -> tuple[str, str, str]:
    """``qwen35-4b/gguf/BF16`` -> (``4B``, ``gguf``, ``BF16``)."""
    model, runtime, quant = cid.split("/", 2)
    return SIZE_OF[model], runtime, quant


def reference_id(size: str, runtime: str) -> str:
    return config_id(size, runtime, REFERENCE[size][runtime])


def reference_of(cid: str) -> str:
    """The same-runtime reference of a config."""
    size, runtime, _ = parse_config_id(cid)
    return reference_id(size, runtime)


def is_reference(cid: str) -> bool:
    return cid == reference_of(cid)


def pair_configs(size: str, pair: dict[str, str]) -> tuple[str, str, str, str]:
    """(MLX reference, MLX quant, GGUF reference, GGUF quant): the order of the format effect."""
    return (reference_id(size, "mlx"), config_id(size, "mlx", pair["mlx"]),
            reference_id(size, "gguf"), config_id(size, "gguf", pair["gguf"]))
