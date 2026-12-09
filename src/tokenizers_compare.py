"""Compare cached tokenizer vocabularies and expose their raw token pieces."""

from transformers import AutoTokenizer


def load_vocab(name: str) -> dict[str, int]:
    """Return tokenizer.get_vocab() for a cached model name or local directory."""
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    return tokenizer.get_vocab()


def vocab_equal(name_a: str, name_b: str) -> bool:
    """True iff both tokenizers map the exact same string set to the same ids."""
    return load_vocab(name_a) == load_vocab(name_b)


def tokenize_sentence(name: str, text: str) -> list[str]:
    """Return the readable token pieces for text under the given tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    return tokenizer.tokenize(text)
