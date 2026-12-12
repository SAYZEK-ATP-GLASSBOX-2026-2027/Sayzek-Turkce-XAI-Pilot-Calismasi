"""Check positional SHAP alignment, including boundary and malformed inputs."""

import pytest

from src.token_alignment import align_scores_to_shap, shap_to_model_index


def test_boundary_mapping_and_subword_order():
    assert shap_to_model_index(["", "a ", "##b", " \n", "c", ""]) == [None, 0, 1, None, 2, None]
    assert align_scores_to_shap(["", "a ", "b"], [1, 2]) == [0.0, 1.0, 2.0]
    assert align_scores_to_shap(["", " "], []) == [0.0, 0.0]
    assert shap_to_model_index([]) == []


@pytest.mark.parametrize("scores", [[], [1, 2], [float("nan")], [float("inf")]])
def test_mismatched_or_nonfinite_scores(scores):
    with pytest.raises(ValueError):
        align_scores_to_shap(["", "a", ""], scores)


@pytest.mark.parametrize("tokens", ["a", [None], [1]])
def test_invalid_token_container(tokens):
    with pytest.raises(ValueError, match="list of strings"):
        shap_to_model_index(tokens)
