# Null calibration of H1, H2, H4 and H5

Written by `samebits.analysis.calibrate`; do not edit by hand. Synthetic data only: no study result enters.

```bash
.venv/bin/python -m samebits.analysis.calibrate --reps 5000 --workers 4 --work <empty scratch dir> --out docs/calibration.md
```

- **Replications:** 5000, each with 10,000 bootstrap resamples and 10,000 permutations (the registered counts). CPU time: 24 minutes.
- **Data:** `synth.null_effects()`: the study's config ids, item lists, categories and counts, with no quantization damage at all, so every effect is truly 0. A config shares each item's random draw with the others with probability 0.9 (the common random numbers of Decision 9). Two BFCL categories are planted outside Decision 11's band, so the pooled BFCL cells hold fewer than 216 items.
- **Monte Carlo error** (one standard error): 0.0031 at a rate of 0.95 or 0.05, 0.0022 at 0.025. For a group of cells it is the spread over replications of the share of cells.
- **▲ / ▼:** above or below the nominal value by more than 1.96 standard errors. About 1 in 20 such comparisons is marked by chance alone, and the permutation test and the percentile interval are discrete here (most paired differences are 0).

## By hypothesis

| claim | items | CI covers 0 (0.95) | CI excludes 0 (0.05) | CI above 0 (0.025) | permutation p < 0.05 (0.05) |
|---|---|---|---|---|---|
| H1 format effect (8 cells) | 60–176 | 0.9517 ± 0.0011 | 0.0483 ± 0.0011 | 0.0235 ± 0.0008 ▼ | 0.0247 ± 0.0008 ▼ |
| H2 interaction (4 cells) | 146–176 | 0.9526 ± 0.0015 | 0.0474 ± 0.0015 | 0.0242 ± 0.0011 | 0.0272 ± 0.0011 ▼ |
| H2 companions (8 cells) | 146–176 | 0.9510 ± 0.0011 | 0.0490 ± 0.0011 | 0.0241 ± 0.0008 | – |
| H4 slope (3 cells) | 120–150 | 0.9405 ± 0.0019 ▼ | 0.0595 ± 0.0019 ▲ | 0.0301 ± 0.0014 ▲ | – |
| H4 slope without 4k (3 cells) | 90–120 | 0.9409 ± 0.0019 ▼ | 0.0591 ± 0.0019 ▲ | 0.0303 ± 0.0014 ▲ | – |
| H5 damage (6 cells) | 281 | 0.9545 ± 0.0012 ▲ | 0.0455 ± 0.0012 ▼ | 0.0218 ± 0.0008 ▼ | – |
| H5 damage 2B - 9B (2 cells) | 281 | 0.9517 ± 0.0022 | 0.0483 ± 0.0022 | 0.0255 ± 0.0016 | – |

## Verdicts

H1 `supported` also needs the estimate above the noise floor and a Holm-adjusted p below 0.05, and H2 needs H1 first, so these rates have no nominal value of their own. The family-wise rate is bounded by 0.05, and H4 `supported` (slope above 0, CI excluding 0) has nominal 0.025.

| verdict or condition | rate |
|---|---|
| any of the 12 core tests: Holm p<0.05 | 0.0188 ± 0.0031 ▼ |
| H1/2B/bfcl supported | 0.0002 (1 of 5000) |
| H1/2B/tau2 supported | 0.0000 (0 of 5000) |
| H1/2B/statecarry supported | 0.0002 (1 of 5000) |
| H1/4B/bfcl supported | 0.0000 (0 of 5000) |
| H1/4B/tau2 supported | 0.0000 (0 of 5000) |
| H1/4B/statecarry supported | 0.0002 (1 of 5000) |
| H1/9B/bfcl supported | 0.0002 (1 of 5000) |
| H1/9B/statecarry supported | 0.0000 (0 of 5000) |
| H2/2B/bfcl supported | 0.0000 (0 of 5000) |
| H2/2B/bfcl margin upper bound < 0 | 0.0000 (0 of 5000) |
| H2/2B/statecarry supported | 0.0000 (0 of 5000) |
| H2/2B/statecarry margin upper bound < 0 | 0.0000 (0 of 5000) |
| H2/4B/bfcl supported | 0.0000 (0 of 5000) |
| H2/4B/bfcl margin upper bound < 0 | 0.0000 (0 of 5000) |
| H2/4B/statecarry supported | 0.0000 (0 of 5000) |
| H2/4B/statecarry margin upper bound < 0 | 0.0000 (0 of 5000) |
| H4/2B supported | 0.0270 ± 0.0022 |
| H4/4B supported | 0.0302 ± 0.0022 ▲ |
| H4/9B supported | 0.0330 ± 0.0022 ▲ |
| H1 holds at 2B | 0.0000 (0 of 5000) |
| H1 holds at 4B | 0.0000 (0 of 5000) |
| H1 holds at 9B | 0.0000 (0 of 5000) |
| H1 headline supported | 0.0000 (0 of 5000) |
| H5 headline supported | 0.0002 (1 of 5000) |

## By cell

| claim | items | CI covers 0 (0.95) | CI excludes 0 (0.05) | CI above 0 (0.025) | permutation p < 0.05 (0.05) |
|---|---|---|---|---|---|
| `H1/2B/bfcl` | 176 | 0.9494 ± 0.0031 | 0.0506 ± 0.0031 | 0.0238 ± 0.0022 | 0.0328 ± 0.0031 ▼ |
| `H1/2B/tau2` | 60 | 0.9512 ± 0.0031 | 0.0488 ± 0.0031 | 0.0240 ± 0.0022 | 0.0204 ± 0.0031 ▼ |
| `H1/2B/statecarry` | 149 | 0.9538 ± 0.0031 | 0.0462 ± 0.0031 | 0.0242 ± 0.0022 | 0.0256 ± 0.0031 ▼ |
| `H1/4B/bfcl` | 176 | 0.9498 ± 0.0031 | 0.0502 ± 0.0031 | 0.0238 ± 0.0022 | 0.0302 ± 0.0031 ▼ |
| `H1/4B/tau2` | 60 | 0.9540 ± 0.0031 | 0.0460 ± 0.0031 | 0.0246 ± 0.0022 | 0.0200 ± 0.0031 ▼ |
| `H1/4B/statecarry` | 146 | 0.9538 ± 0.0031 | 0.0462 ± 0.0031 | 0.0228 ± 0.0022 | 0.0274 ± 0.0031 ▼ |
| `H1/9B/bfcl` | 173 | 0.9484 ± 0.0031 | 0.0516 ± 0.0031 | 0.0238 ± 0.0022 | 0.0294 ± 0.0031 ▼ |
| `H1/9B/statecarry` | 109 | 0.9536 ± 0.0031 | 0.0464 ± 0.0031 | 0.0210 ± 0.0022 | 0.0120 ± 0.0031 ▼ |
| `H2/2B/bfcl` | 176 | 0.9556 ± 0.0031 | 0.0444 ± 0.0031 | 0.0222 ± 0.0022 | 0.0248 ± 0.0031 ▼ |
| `H2/2B/statecarry` | 149 | 0.9528 ± 0.0031 | 0.0472 ± 0.0031 | 0.0244 ± 0.0022 | 0.0258 ± 0.0031 ▼ |
| `H2/4B/bfcl` | 176 | 0.9464 ± 0.0031 | 0.0536 ± 0.0031 | 0.0278 ± 0.0022 | 0.0338 ± 0.0031 ▼ |
| `H2/4B/statecarry` | 146 | 0.9554 ± 0.0031 | 0.0446 ± 0.0031 | 0.0222 ± 0.0022 | 0.0242 ± 0.0031 ▼ |
| `H2/2B/bfcl/e_plain` | 176 | 0.9488 ± 0.0031 | 0.0512 ± 0.0031 | 0.0236 ± 0.0022 | – |
| `H2/2B/bfcl/e_cal` | 176 | 0.9486 ± 0.0031 | 0.0514 ± 0.0031 | 0.0248 ± 0.0022 | – |
| `H2/2B/statecarry/e_plain` | 149 | 0.9540 ± 0.0031 | 0.0460 ± 0.0031 | 0.0238 ± 0.0022 | – |
| `H2/2B/statecarry/e_cal` | 149 | 0.9552 ± 0.0031 | 0.0448 ± 0.0031 | 0.0222 ± 0.0022 | – |
| `H2/4B/bfcl/e_plain` | 176 | 0.9504 ± 0.0031 | 0.0496 ± 0.0031 | 0.0234 ± 0.0022 | – |
| `H2/4B/bfcl/e_cal` | 176 | 0.9460 ± 0.0031 | 0.0540 ± 0.0031 | 0.0274 ± 0.0022 | – |
| `H2/4B/statecarry/e_plain` | 146 | 0.9530 ± 0.0031 | 0.0470 ± 0.0031 | 0.0230 ± 0.0022 | – |
| `H2/4B/statecarry/e_cal` | 146 | 0.9518 ± 0.0031 | 0.0482 ± 0.0031 | 0.0248 ± 0.0022 | – |
| `H4/2B` | 150 | 0.9466 ± 0.0031 | 0.0534 ± 0.0031 | 0.0270 ± 0.0022 | – |
| `H4/4B` | 150 | 0.9412 ± 0.0031 ▼ | 0.0588 ± 0.0031 ▲ | 0.0302 ± 0.0022 ▲ | – |
| `H4/9B` | 120 | 0.9338 ± 0.0031 ▼ | 0.0662 ± 0.0031 ▲ | 0.0330 ± 0.0022 ▲ | – |
| `H4/2B/without_4k` | 120 | 0.9364 ± 0.0031 ▼ | 0.0636 ± 0.0031 ▲ | 0.0310 ± 0.0022 ▲ | – |
| `H4/4B/without_4k` | 120 | 0.9344 ± 0.0031 ▼ | 0.0656 ± 0.0031 ▲ | 0.0352 ± 0.0022 ▲ | – |
| `H4/9B/without_4k` | 90 | 0.9520 ± 0.0031 | 0.0480 ± 0.0031 | 0.0246 ± 0.0022 | – |
| `H5/damage/gguf/2B` | 281 | 0.9546 ± 0.0031 | 0.0454 ± 0.0031 | 0.0210 ± 0.0022 | – |
| `H5/damage/gguf/4B` | 281 | 0.9520 ± 0.0031 | 0.0480 ± 0.0031 | 0.0240 ± 0.0022 | – |
| `H5/damage/gguf/9B` | 281 | 0.9564 ± 0.0031 ▲ | 0.0436 ± 0.0031 ▼ | 0.0174 ± 0.0022 ▼ | – |
| `H5/damage/mlx/2B` | 281 | 0.9572 ± 0.0031 ▲ | 0.0428 ± 0.0031 ▼ | 0.0218 ± 0.0022 | – |
| `H5/damage/mlx/4B` | 281 | 0.9518 ± 0.0031 | 0.0482 ± 0.0031 | 0.0258 ± 0.0022 | – |
| `H5/damage/mlx/9B` | 281 | 0.9552 ± 0.0031 | 0.0448 ± 0.0031 | 0.0206 ± 0.0022 ▼ | – |
| `H5/diff_2B_9B/gguf` | 281 | 0.9484 ± 0.0031 | 0.0516 ± 0.0031 | 0.0262 ± 0.0022 | – |
| `H5/diff_2B_9B/mlx` | 281 | 0.9550 ± 0.0031 | 0.0450 ± 0.0031 | 0.0248 ± 0.0022 | – |
