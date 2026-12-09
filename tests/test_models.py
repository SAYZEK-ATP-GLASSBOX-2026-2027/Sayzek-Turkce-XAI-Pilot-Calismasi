"""Exercise the real classifier loader only when its files are cached."""


def test_load_classifier_has_two_labels(cached_berturk):
    from src.models import load_classifier

    model, tokenizer, device = load_classifier(cached_berturk)
    assert model.config.num_labels == 2
    assert model.config.label2id == {"Negative": 0, "Positive": 1}
    assert tokenizer("Bu filmi beğendim.")["input_ids"]
    assert next(model.parameters()).device.type == device.type
