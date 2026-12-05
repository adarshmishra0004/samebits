"""Prompt rendering shared by every config.

The chat template and tokenizer always come from the ORIGINAL HF checkpoint, never
from a GGUF's embedded template or an MLX folder. Both runtimes therefore receive the
exact same token IDs, and generated tokens are decoded by the same tokenizer.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

# Both runtimes stop on the same tokens and strip them the same way (PREREGISTRATION decision 18). llama.cpp always ends
# generation on the three FIM tokens below (its end-of-generation set, src/llama-vocab.cpp), so MLX has to as well.
DEFAULT_STOP_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>")


class UnsupportedContent(ValueError):
    pass


def _args_to_dict(arguments: Any) -> dict:
    """OpenAI sends tool-call arguments as a JSON string; templates need a mapping."""
    if isinstance(arguments, dict):
        return arguments
    if arguments in (None, ""):
        return {}
    if isinstance(arguments, str):
        try:
            val = json.loads(arguments)
        except json.JSONDecodeError:
            return {}
        return val if isinstance(val, dict) else {}
    return {}


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and p.get("type") in (None, "text", "input_text", "output_text") and "text" in p:
                parts.append(p["text"])
            else:
                kind = p.get("type") if isinstance(p, dict) else type(p).__name__
                raise UnsupportedContent(f"unsupported content part: {kind}")
        return "".join(parts)
    raise UnsupportedContent(f"unsupported content type: {type(content).__name__}")


def normalize_messages(messages: list[dict]) -> list[dict]:
    """Turn OpenAI chat messages into the shape HF chat templates expect."""
    out: list[dict] = []
    for m in messages:
        role = m.get("role")
        if role == "developer":
            role = "system"
        nm: dict[str, Any] = {"role": role, "content": _content_to_text(m.get("content"))}
        if role == "assistant":
            if isinstance(m.get("reasoning_content"), str):
                nm["reasoning_content"] = m["reasoning_content"]
            calls = m.get("tool_calls") or []
            if calls:
                nm["tool_calls"] = [
                    {
                        "id": tc.get("id"),
                        "type": "function",
                        "function": {
                            "name": (tc.get("function") or {}).get("name", ""),
                            "arguments": _args_to_dict((tc.get("function") or {}).get("arguments")),
                        },
                    }
                    for tc in calls
                ]
        elif role == "tool":
            if m.get("tool_call_id") is not None:
                nm["tool_call_id"] = m["tool_call_id"]
            if m.get("name"):
                nm["name"] = m["name"]
        out.append(nm)
    return out


@dataclass
class Rendered:
    text: str
    ids: list[int]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.ids).encode()).hexdigest()


class ChatRenderer:
    def __init__(self, tokenizer: Any, *, enable_thinking: bool = False, stop_tokens: tuple[str, ...] = DEFAULT_STOP_TOKENS):
        self.tokenizer = tokenizer
        self.enable_thinking = enable_thinking
        ids: set[int] = set()
        for tok in stop_tokens:
            tid = tokenizer.convert_tokens_to_ids(tok)
            unk = getattr(tokenizer, "unk_token_id", None)
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                ids.add(tid)
        eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos, int):
            ids.add(eos)
        if not ids:
            raise ValueError("no stop token ids found in tokenizer")
        self.stop_ids = frozenset(ids)

    @classmethod
    def from_pretrained(cls, path: str, **kw: Any) -> "ChatRenderer":
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(path), **kw)

    def render(self, messages: list[dict], tools: list[dict] | None = None) -> Rendered:
        msgs = normalize_messages(messages)
        text = self.tokenizer.apply_chat_template(
            msgs,
            tools=tools or None,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=self.enable_thinking,
        )
        ids = list(self.tokenizer.encode(text, add_special_tokens=False))
        return Rendered(text=text, ids=ids)

    def decode(self, ids: list[int]) -> str:
        # keep special tokens: <tool_call>, <think> etc. are special tokens in Qwen3.5
        return self.tokenizer.decode([i for i in ids if i not in self.stop_ids], skip_special_tokens=False)
