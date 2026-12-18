"""Run the classifier on 15 hand-labeled sentences and report the results."""

from sentiment import predict_sentiment

TEST_CASES = [
    ("I absolutely love this phone, the camera is amazing.", "Positive"),
    ("The support team was friendly and solved my problem quickly.", "Positive"),
    ("This was the best meal I have had all year.", "Positive"),
    ("I am really happy with how the project turned out.", "Positive"),
    ("The new update made the app twice as fast.", "Positive"),
    ("The delivery was late and the package was damaged.", "Negative"),
    ("I hate how slow and buggy this app is.", "Negative"),
    ("The movie was boring and a complete waste of money.", "Negative"),
    ("I waited two hours and nobody ever called me back.", "Negative"),
    ("Oh great, my flight got cancelled again.", "Negative"),
    ("The meeting is scheduled for 3 PM on Tuesday.", "Neutral"),
    ("The package contains two cables and a manual.", "Neutral"),
    ("The store opens at nine and closes at six.", "Neutral"),
    ("The train to Newark departs from platform four.", "Neutral"),
    ("Please share the quarterly report with the finance team.", "Neutral"),
]

INVALID_INPUTS = ["", "   ", None, 42, ["a", "list"]]


def main():
    print("SENTIMENT PREDICTIONS")
    print(f"{'#':>2}  {'Expected':<9} {'Predicted':<9} {'Score':>7}  {'':<5}  Sentence")
    correct = {"Positive": 0, "Negative": 0, "Neutral": 0}
    total = {"Positive": 0, "Negative": 0, "Neutral": 0}
    for number, (text, expected) in enumerate(TEST_CASES, start=1):
        result = predict_sentiment(text)
        is_correct = result["sentiment"] == expected
        total[expected] += 1
        correct[expected] += is_correct
        mark = "ok" if is_correct else "WRONG"
        print(
            f"{number:>2}  {expected:<9} {result['sentiment']:<9} "
            f"{result['score']:>+7.4f}  {mark:<5}  {text}"
        )

    print("\nACCURACY")
    for label in total:
        print(f"{label:<9} {correct[label]}/{total[label]}")
    hits, count = sum(correct.values()), sum(total.values())
    print(f"{'Overall':<9} {hits}/{count} ({hits / count:.0%})")

    print("\nINPUT VALIDATION")
    for value in INVALID_INPUTS:
        try:
            predict_sentiment(value)
            print(f"{value!r:<15} accepted (unexpected)")
        except (TypeError, ValueError) as error:
            print(f"{value!r:<15} {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
