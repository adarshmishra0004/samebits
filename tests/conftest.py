import json
import os
from pathlib import Path

import pytest

STOP = 0x110001  # beyond the Unicode range, so it can never come from encode()


class FakeTokenizer:
    """Character-level tokenizer with a tiny chat template, for plumbing tests."""

    eos_token_id = STOP
    unk_token_id = None

    def convert_tokens_to_ids(self, tok):
        return STOP if tok == "<|im_end|>" else None

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, tokenize=False,
                            enable_thinking=None, **kw):
        if not messages:
            raise ValueError("No messages provided.")
        parts = []
        if tools:
            parts.append("TOOLS:" + json.dumps([t["function"]["name"] for t in tools]))
        for m in messages:
            parts.append(f"{m['role']}: {m['content']}")
            for tc in m.get("tool_calls", []):
                parts.append(f"CALL {tc['function']['name']} {json.dumps(tc['function']['arguments'], sort_keys=True)}")
        if add_generation_prompt:
            parts.append("assistant:" + ("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"))
        return "\n".join(parts)

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids if i < 0x110000)


@pytest.fixture
def fake_tokenizer():
    return FakeTokenizer()


def hf_dir(name: str = "Qwen3.5-4B") -> Path:
    return Path(os.environ.get("MODELS_DIR", Path.home() / "llm-models/samebits")) / "hf" / name


@pytest.fixture
def qwen_tokenizer_dir():
    d = hf_dir()
    if not (d / "tokenizer.json").exists():
        pytest.skip(f"Qwen3.5 tokenizer not downloaded at {d}")
    return d


@pytest.fixture(autouse=True)
def _prompt_renderers_for_fake_repositories(monkeypatch):
    """``verify`` rebuilds every ``trace/2`` prompt with the study's tokenizers. The throwaway repositories of the tests
    (no configs/models.yaml, or one without tokenizers) trace with :class:`FakeTokenizer`, so they rebuild with it."""
    try:
        from samebits import verify as verify_mod
    except ModuleNotFoundError as e:
        if e.name != "pyarrow":
            raise
        return                    # .venv-bench has no pyarrow, so nothing there can call verify
    from samebits.chat import ChatRenderer

    real = verify_mod.study_renderers

    def renderers(layout):
        if layout.root == Path(__file__).resolve().parents[1]:
            return real(layout)
        study = real(layout) if (layout.configs / "models.yaml").exists() else None

        def get(config_id: str, thinking: bool):
            if study is not None:
                try:
                    return study(config_id, thinking)
                except Exception:
                    pass
            return ChatRenderer(FakeTokenizer(), enable_thinking=thinking)

        return get

    monkeypatch.setattr(verify_mod, "study_renderers", renderers)


# ------------------------------------------------------------------ one synthetic study, built once per session
TEST_BOOT, TEST_PERM = 1000, 2000      # small, so that the suite stays light; the study uses 10,000


@pytest.fixture(scope="session")
def planted():
    """(rows, planted probabilities) of a synthetic study with the default effects."""
    from samebits.analysis.synth import generate

    return generate(seed=0)


@pytest.fixture(scope="session")
def planted_items(planted):
    from samebits.analysis.load import Items
    from samebits.analysis.synth import to_table

    return Items.from_table(to_table(planted[0]))


@pytest.fixture(scope="session")
def planted_claims(planted_items):
    """(Analysis, {claim id: record}) of the synthetic study."""
    from samebits.analysis.claims import build_records
    from samebits.analysis.context import Analysis
    from samebits.analysis.load import read_manifests

    an = Analysis(planted_items, n_boot=TEST_BOOT, n_perm=TEST_PERM,
                  manifests=read_manifests(planted_items.configs())[0])
    return an, {r["id"]: r for r in build_records(an)}
