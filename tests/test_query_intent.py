import pytest

from backend.services.query_intent import detect_intent, Intent


@pytest.mark.parametrize(
    "query,expected",
    [
        ("What documents do you have?", Intent.INVENTORY),
        ("Which files have I uploaded?", Intent.INVENTORY),
        ("Summarize the methodology", Intent.SUMMARY),
        ("Give me a summary of chapter 2", Intent.SUMMARY),
        ("Extract the dataset details", Intent.EXTRACT),
        ("What experiments were run?", Intent.EXTRACT),
        ("Compare the results of paper A and paper B", Intent.COMPARISON),
        ("What is the difference between model X and model Y?", Intent.COMPARISON),
        ("What are its limitations?", Intent.FOLLOW_UP),
        ("How does that compare to their baseline?", Intent.COMPARISON),
        ("What is the capital of France?", Intent.NORMAL),
        ("How does the attention mechanism work?", Intent.NORMAL),
    ],
)
def test_detect_intent(query, expected):
    assert detect_intent(query) == expected
