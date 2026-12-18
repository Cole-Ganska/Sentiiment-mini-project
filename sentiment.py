import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

nltk.download("vader_lexicon", quiet=True)
analyzer = SentimentIntensityAnalyzer()


def predict_sentiment(text):
    # Input checks
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")
    if text.strip() == "":
        raise ValueError("Input is empty. Please enter some text.")

    # VADER gives a score from -1 (very negative) to +1 (very positive)
    score = analyzer.polarity_scores(text)["compound"]

    # Turn the score into a label
    if score >= 0.05:
        label = "Positive"
    elif score <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return {"text": text, "sentiment": label, "score": score}


if __name__ == "__main__":
    print("Type a sentence and press Enter. Type 'quit' to exit.")
    while True:
        text = input("> ")
        if text == "quit":
            break
        try:
            result = predict_sentiment(text)
            print(result["sentiment"], result["score"])
        except ValueError as error:
            print("Error:", error)
