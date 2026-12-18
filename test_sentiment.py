import pytest

from sentiment import predict_sentiment


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I love this!", "Positive"),
        ("This is terrible.", "Negative"),
        ("The box is on the table.", "Neutral"),
    ],
)
def test_clear_cases(text, expected):
    assert predict_sentiment(text)["sentiment"] == expected


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_input_is_rejected(text):
    with pytest.raises(ValueError):
        predict_sentiment(text)


@pytest.mark.parametrize("value", [None, 42, 3.5, ["text"], b"bytes"])
def test_non_string_input_is_rejected(value):
    with pytest.raises(TypeError):
        predict_sentiment(value)
