# LEDGER

One line per closed run. Append only. Commit this file the day a run closes (PLAN.md §2).

- `trace_last_hash`: the chain head in the trace's close record. Rewriting a trace cannot reproduce it.
- `run_json_sha256`, `results_sha256`: hashes of `run.json` and `results.jsonl` as they were when the run closed.
- `prev_line_sha256`: sha256 of the entry line before this one (64 zeros for the first), so a line cannot be edited,
  removed or reordered without breaking every line after it.
- The first three columns are the contract (docs/CONTRACTS.md §8); the rest extend it.

| run_id | trace_last_hash | date | n_events | run_json_sha256 | results_sha256 | prev_line_sha256 |
|---|---|---|---|---|---|---|
| 20261203T183324-qwen35-4b_gguf_BF16-s0-statecarry | 85c92ab840004afc9fa9ac741ffed09d4ec55196d64feeb2216526f4259bf3c1 | 2026-12-03 | 72 | 090375fa3766767828768e858ec57d2b068a31fed22f5fb4d3f72eff9f96bf16 | e83867118750ac8f609c5b9b2577aede3dfa86e59b637ae828e683f7fe2bf155 | 0000000000000000000000000000000000000000000000000000000000000000 |
| 20261203T185145-qwen35-4b_mlx_bf16-s0-statecarry | 10447f139de2e9140088fbd3c7d691f727bcc0de8f70bd7f521413314f9b8858 | 2026-12-03 | 72 | 3f1dd22b25a6dbefdc917ac20435424b8125f5c6ab8be50b525900d2be1b4bda | c27e3ae31d57c413bdb607eff771f311f3436cba43d14324cdcb28ba2065870a | 015c27a2dfe07b1d92024ede0c1270a9b7991b7434f775c8f3fb18c4055f4313 |
| 20261203T190336-qwen35-2b_gguf_BF16-s0-statecarry | abf4dcdba6314f82302ffce57e59855b3ec7fb902b0e001d04d1410055628175 | 2026-12-03 | 72 | 1a28538c4e962059416a83518b312032c66a1e506df7b1e56b1ecb28f117ba46 | ebe93e47f52422ffe8118f1ebec9a0d4a461828099668a34540d28ac2423010c | 5cae0b3d630f0dfa8f90c523b4b66228c0f1c44351a885bf032e78715cea025d |
| 20261203T191056-qwen35-2b_mlx_bf16-s0-statecarry | ce055b250881fe9c9ffbb6fe3db4069d24d9af68debed79b354cf3e75392e464 | 2026-12-03 | 72 | 5d607c746a4634724ea5ed0d815257464643d7294005e73efa8122bedd04d414 | f53475cbb8a0ed6164c24bf3a2df855f235893a0638cc20b10bd654eb1db94bb | 15bf2f1974b60f2ac5032e593d95cc3c561d6a1d404deb54023a8f20c3c3d315 |
| 20261203T191545-qwen35-9b_gguf_Q8_0-s0-statecarry | 079fe65c845391f6aaeed7f476f1f6d22a858dd0477aac9202cef95e35125b3e | 2026-12-03 | 72 | 2c4e4c54766e42c4b822668ba4700cfe8ba7a6e9aaa8f322bf9b0795eb7b10a9 | abb5a9ec0b34622cf661ddb5eeea35075eff5414aa50ce27fa278511d19ccd19 | b2874858a4204d510d0af3f687f9526541cb8b2100993df53f7079536249056a |
| 20261203T194204-qwen35-9b_mlx_8bit-s0-statecarry | 0e17d04767d8a6a512884ec1792fa93e1664dd5579eefe758852a5a0bbfea78a | 2026-12-03 | 72 | 578b6877b56f4f4a013c8ca0a085b2d1bea7215c73c102cb1e220195015c4f13 | 9c9aadb66429226f3d9bc0117bb642cbe4311d7c07c15fc3baa504cb893b48f3 | 09cef4b9818181f16d77f578cb0eb2281be021e20140ba40fb9b2bc75e020af5 |
