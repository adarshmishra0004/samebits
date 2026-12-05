"""Checks against the real Qwen3.5 chat template (skipped until the tokenizer is downloaded)."""
from samebits import toolparse
from samebits.chat import ChatRenderer, normalize_messages
from samebits.fixtures import TOOLS, parity_fixtures

ARGS = {
    "title": "Design review\nwith notes",
    "start": "2027-01-20T15:00:00+05:30",
    "duration_minutes": 45,
    "attendees": ["asha@example.com", "ravi@example.com"],
    "reminder": {"minutes_before": 10},
    "private": True,
}


def test_stop_ids_and_no_bos(qwen_tokenizer_dir):
    r = ChatRenderer.from_pretrained(str(qwen_tokenizer_dir))
    assert r.stop_ids == frozenset({248044, 248046, 248063, 248064, 248065})     # decision 18: im_end, endoftext, the 3 FIM tokens
    ids = r.render([{"role": "user", "content": "hi"}]).ids
    assert ids[0] == r.tokenizer.convert_tokens_to_ids("<|im_start|>")


def test_non_thinking_generation_prompt(qwen_tokenizer_dir):
    r = ChatRenderer.from_pretrained(str(qwen_tokenizer_dir), enable_thinking=False)
    assert r.render([{"role": "user", "content": "hi"}]).text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    r2 = ChatRenderer.from_pretrained(str(qwen_tokenizer_dir), enable_thinking=True)
    assert r2.render([{"role": "user", "content": "hi"}]).text.endswith("<|im_start|>assistant\n<think>\n")


def test_parser_round_trips_the_official_template(qwen_tokenizer_dir):
    """Render a tool call with the official template, parse it back, get the same typed arguments."""
    r = ChatRenderer.from_pretrained(str(qwen_tokenizer_dir))
    msgs = normalize_messages([
        {"role": "user", "content": "book it"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "create_event", "arguments": ARGS}},
            {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Pune", "unit": "celsius"}}},
        ]},
    ])
    text = r.tokenizer.apply_chat_template(msgs, tools=TOOLS, tokenize=False, add_generation_prompt=False)
    turn = text.rsplit("<|im_start|>assistant\n", 1)[1].split("<|im_end|>", 1)[0]
    out = toolparse.parse(turn, TOOLS, thinking=True)  # history turns carry an (empty) <think> block
    assert out.strict_ok, out.to_diag()
    assert [(c.name, c.arguments) for c in out.calls] == [
        ("create_event", ARGS), ("get_weather", {"city": "Pune", "unit": "celsius"})]


def test_all_parity_fixtures_render(qwen_tokenizer_dir):
    r = ChatRenderer.from_pretrained(str(qwen_tokenizer_dir))
    for fx in parity_fixtures():
        rendered = r.render(fx["messages"], fx["tools"])
        assert rendered.ids and "<|im_start|>assistant\n" in rendered.text, fx["id"]
        assert r.tokenizer.decode(rendered.ids, skip_special_tokens=False) == rendered.text, fx["id"]
