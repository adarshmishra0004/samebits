import pytest

from samebits.chat import ChatRenderer, UnsupportedContent, normalize_messages
from tests.conftest import STOP


def test_normalize_openai_messages():
    msgs = normalize_messages([
        {"role": "developer", "content": "be brief"},
        {"role": "user", "content": [{"type": "text", "text": "hi "}, {"type": "text", "text": "there"}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Pune"}'}},
            {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": "not json"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "31C"},
    ])
    assert msgs[0] == {"role": "system", "content": "be brief"}
    assert msgs[1]["content"] == "hi there"
    assert msgs[2]["content"] == ""
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == {"city": "Pune"}
    assert msgs[2]["tool_calls"][1]["function"]["arguments"] == {}
    assert msgs[3] == {"role": "tool", "content": "31C", "tool_call_id": "c1"}


def test_images_are_rejected():
    with pytest.raises(UnsupportedContent):
        normalize_messages([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}])


def test_renderer_stop_ids_and_decode(fake_tokenizer):
    r = ChatRenderer(fake_tokenizer)
    assert r.stop_ids == frozenset({STOP})
    rendered = r.render([{"role": "user", "content": "hi"}])
    assert rendered.text.endswith("assistant:<think>\n\n</think>\n\n")
    assert rendered.ids == [ord(c) for c in rendered.text]
    assert r.decode([ord("o"), ord("k"), STOP]) == "ok"
