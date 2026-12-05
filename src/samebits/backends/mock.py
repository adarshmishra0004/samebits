"""Scripted backend for unit tests: decodes the prompt, asks a Python function for
the reply text, and returns it as token IDs plus a stop token."""
from __future__ import annotations

from typing import Any, Callable

from .base import GenResult, SamplingParams


class MockBackend:
    name = "mock"

    def __init__(self, tokenizer: Any, responder: Callable[[str], str]):
        self.tokenizer = tokenizer
        self.responder = responder
        self.calls: list[dict[str, Any]] = []

    def info(self) -> dict[str, Any]:
        return {"backend": self.name}

    def generate(self, prompt_ids: list[int], params: SamplingParams, stop_ids: frozenset[int]) -> GenResult:
        prompt_text = self.tokenizer.decode(prompt_ids, skip_special_tokens=False)
        self.calls.append({"prompt_text": prompt_text, "params": params})
        ids = list(self.tokenizer.encode(self.responder(prompt_text), add_special_tokens=False))
        finish, stop = "stop", min(stop_ids)
        if len(ids) > params.max_tokens:
            ids, finish, stop = ids[: params.max_tokens], "length", None
        return GenResult(ids, finish, stop, len(prompt_ids), 1.0, 1.0, extra={"decode_steps": len(ids)},
                         prompt_n=len(prompt_ids), cache_n=0)       # a script has no prompt cache


# ------------------------------------------------------------------ a scripted "model" for whole-pipeline shake-downs
_TOOL_CALL = "<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def _call(name: str, **args: object) -> str:
    return _TOOL_CALL.format(name=name, params="".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items()))


def scripted_responder(prompt: str) -> str:
    """The reply of the scripted model used by ``samebits run --mock`` and the end-to-end test. It runs nothing.

    * A StateCarry prompt (a buried value in the first tool result, a final request to act on it) is answered
      with the right call: the "model" reads the value out of the prompt like an oracle, so the success path of
      adapters and scoring is exercised.
    * Every other prompt gets one fixed sentence and no tool call: BFCL irrelevance passes, everything that
      needs a call fails, tau2 conversations run to their end. The canary prompts are among these, so they are
      bit-identical every time.
    """
    import json
    import re

    responses = re.findall(r"<tool_response>\n(.*?)\n</tool_response>", prompt, re.S)
    users = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", prompt, re.S)
    if responses and users and "operations assistant" in prompt:
        try:
            first = json.loads(responses[0])
        except json.JSONDecodeError:
            first = {}
        final = users[-1]
        if (b := first.get("booking")) and "cancel" in final:
            return _call("cancel_booking", booking_code=b["booking_code"])
        if (o := first.get("order")) and "refund" in final and "total" in o:     # version 1's order; 2's has no total
            return _call("issue_refund", payment_id=o["payment_id"], amount=o["total"])
        if (t := first.get("ticket")) and "close" in final:
            return _call("close_ticket", ticket_id=t["ticket_id"])
        if (a := first.get("account")) and (m := re.search(r"move (\d+) euros", final)):
            return _call("transfer_funds", to_account=a["account_number"], amount=int(m.group(1)))
    return "I cannot help with that using the available functions."
