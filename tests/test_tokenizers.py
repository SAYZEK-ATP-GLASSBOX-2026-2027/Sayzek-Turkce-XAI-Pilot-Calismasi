"""Check offline tokenizer comparisons and exact token-to-id equality."""

import pytest

from conftest import hf_cache_has


BERTURK = "dbmdz/bert-base-turkish-cased"
ELECTRA = "dbmdz/electra-base-turkish-cased-discriminator"
XLMR = "xlm-roberta-base"


def test_vocab_equal_dbmdz():
    for name in (BERTURK, ELECTRA):
        if not hf_cache_has(name):
            pytest.skip(f"No complete local cache for {name}.")
    from src.tokenizers_compare import vocab_equal

    assert vocab_equal(BERTURK, ELECTRA) is True


def test_vocab_not_equal_xlmr():
    for name in (BERTURK, XLMR):
        if not hf_cache_has(name):
            pytest.skip(f"No complete local cache for {name}.")
    from src.tokenizers_compare import vocab_equal

    assert vocab_equal(BERTURK, XLMR) is False


def test_tokenize_sentence_returns_list():
    if not hf_cache_has(BERTURK):
        pytest.skip(f"No complete local cache for {BERTURK}.")
    from src.tokenizers_compare import tokenize_sentence

    tokens = tokenize_sentence(BERTURK, "Bu film harikaydı.")
    assert isinstance(tokens, list)
    assert tokens
    assert all(isinstance(token, str) for token in tokens)


@pytest.mark.parametrize("other, expected", [
    ({"Bu": 0, "film": 1}, True),
    ({"Bu": 1, "film": 0}, False),
    ({"Bu": 0, "dizi": 1}, False),
    ({"Bu": 0}, False),
])
def test_vocab_equality_checks_tokens_and_ids(monkeypatch, other, expected):
    from src import tokenizers_compare

    vocabs = {"first": {"Bu": 0, "film": 1}, "second": other}
    monkeypatch.setattr(tokenizers_compare, "load_vocab", vocabs.__getitem__)
    assert tokenizers_compare.vocab_equal("first", "second") is expected
