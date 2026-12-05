"""Opening one model for a replay, with the study's own settings. Nothing is loaded on import."""
from __future__ import annotations

import contextlib
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

from .trajectories import REPO, Call

SERVE_SCRIPT = REPO / "scripts" / "serve_llamacpp.sh"      # the benchmark's llama-server, ``--load-mode none`` included
# Decision 17: no host-memory prompt cache (default 8 GiB, next to a 9 GB model), and no context checkpoints (a hybrid
# model otherwise copies the recurrent state to a checkpoint on every one-token request)
REPLAY_FLAGS = ("--cache-ram", "0", "--ctx-checkpoints", "0")


def model_path(config: str) -> Path:
    from samebits.ledger import Layout
    from samebits.runner import LocalLauncher

    return LocalLauncher(Layout.at(REPO)).model_path(config)


def renderer_for(config: str) -> Any:
    from samebits.chat import ChatRenderer
    from samebits.ledger import Layout
    from samebits.runner import LocalLauncher

    return ChatRenderer.from_pretrained(str(LocalLauncher(Layout.at(REPO)).tokenizer_dir(config)))


def context_for(calls: Sequence[Call]) -> int:
    """llama-server ``-c``, and the same ceiling for MLX: the longest replayed sequence, rounded up to 4096 (never
    below the canaries' needs)."""
    longest = max((len(c.prompt_ids) + len(c.targets) for c in calls), default=0)
    return max((longest + 16 + 4095) // 4096 * 4096, 8192)


def server_command(gguf: Path, port: int, ctx: int) -> list[str]:
    """The study's server script, with its own settings, and the two flags of the replay appended. The script takes
    no extra arguments, so its last line is read and run from here."""
    text = SERVE_SCRIPT.read_text(encoding="utf-8").replace("\\\n", " ")
    line = next(x for x in text.splitlines() if x.startswith("exec "))
    words = shlex.split(line)[1:]
    values = {"$LLAMA_BIN/llama-server": str(REPO / "third_party/llama.cpp/build/bin/llama-server"),
              "$GGUF": str(gguf), "$PORT": str(port), "$CTX": str(ctx)}
    return [values.get(w, w) for w in words] + list(REPLAY_FLAGS)


class Server:
    """llama-server as :func:`server_command` starts it."""

    def __init__(self, gguf: Path, ctx: int, log_path: Path):
        import httpx

        from samebits.runner import free_port

        port = free_port()
        self.url = f"http://127.0.0.1:{port}"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log_path, "ab")
        self.proc = subprocess.Popen(server_command(gguf, port, ctx), stdout=self.log, stderr=self.log,
                                     start_new_session=True)
        for _ in range(900):
            try:
                if httpx.get(f"{self.url}/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited, see {log_path}")
            time.sleep(1)
        self.stop()
        raise RuntimeError("llama-server did not become healthy")

    def stop(self) -> None:
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(60)
        self.log.close()


@contextlib.contextmanager
def open_backend(config: str, ctx: int, log_path: Path) -> Iterator[Any]:
    """The backend of ``config``. One per process: a replay stage exits to free the memory."""
    if config.split("/")[1] == "gguf":
        from samebits.backends.llamacpp import LlamaCppBackend

        server = Server(model_path(config), ctx, log_path)
        try:
            yield LlamaCppBackend(server.url)
        finally:
            server.stop()
    else:
        from samebits.backends.mlx_backend import MLXBackend

        yield MLXBackend(str(model_path(config)), fp32_head=config.endswith("fp32head"), n_ctx=ctx)


def gpu_is_busy() -> str:
    found = subprocess.run(["pgrep", "-fl", r"llama-server|samebits\.proxy|samebits run|samebits\.artifacts"],
                           capture_output=True, text=True).stdout
    return "\n".join(line[:160] for line in found.splitlines() if "pgrep" not in line and "zsh -c" not in line)
