"""samebits.proxy with the scripted mock backend: the real proxy code (HF template, tokenizer, tool parser,
hash-chained trace) in front of a backend that never runs a model. For adapter plumbing checks only.

    python -m samebits.bench.mock_proxy --tokenizer ~/llm-models/samebits/hf/Qwen3.5-4B \
        --config-id qwen35-4b/mock/scripted --trace runs/<run_id>/trace.jsonl --port 8100

The mock "model" never calls a tool; it always answers with one fixed sentence. So BFCL irrelevance items pass
and everything that needs a tool call fails: the point is that every request travels the real path.
"""
from __future__ import annotations

import argparse
import json
import os

from ..backends.mock import MockBackend
from ..chat import ChatRenderer
from ..proxy import ProxyConfig, create_app

REPLY = "I cannot help with that using the available functions."


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--config-id", required=True)
    ap.add_argument("--trace")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    args = ap.parse_args(argv)

    import uvicorn

    renderer = ChatRenderer.from_pretrained(args.tokenizer)
    cfg = ProxyConfig(config_id=args.config_id, temperature=0.7, top_p=0.8, top_k=20, run_seed=0, trace_path=args.trace)
    app = create_app(MockBackend(renderer.tokenizer, lambda prompt: REPLY), renderer, cfg)
    print(json.dumps({"mock_backend": True, "config": args.config_id, "pid": os.getpid()}), flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
