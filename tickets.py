
# AI-assisted (ChatGPT), checked by me.

import sys
import re
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix

CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]


def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-z0-9 ]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def build_text_model():

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2)
        )),

        ("nb", MultinomialNB(alpha=0.1))
    ])

    return model


def train_and_evaluate(df):

    X = df["text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    model = build_text_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(
            accuracy_score(y_test, predictions), 3
        ),
        "macro_f1": round(
            f1_score(y_test, predictions, average="macro"), 3
        )
    }

    return model, metrics, X_test, y_test


def top_words(model, category, n=5):

    words = model.named_steps["tfidf"].get_feature_names_out()

    nb = model.named_steps["nb"]

    index = list(nb.classes_).index(category)

    scores = nb.feature_log_prob_[index]

    ranked = sorted(
        zip(words, scores),
        key=lambda x: (-x[1], x[0])
    )

    return [word for word, score in ranked[:n]]


def predict_ticket(model, text, min_confidence=0.5):

    probabilities = model.predict_proba([text])[0]

    index = probabilities.argmax()

    category = model.classes_[index]

    probability = round(float(probabilities[index]), 2)

    if probability < min_confidence:
        category = "needs_human"

    return category, probability


# AI-assisted (ChatGPT), checked by me.

def main(argv=None):

    args = sys.argv[1:] if argv is None else argv

    if not args:
        print(
            'Usage: python tickets.py "<ticket text>"',
            file=sys.stderr
        )
        return 1

    # Load all ticket data
    df = pd.read_csv("data/tickets.csv")

    # Train on all available tickets
    model = build_text_model()
    model.fit(df["text"], df["category"])

    # Predict the new ticket
    text = " ".join(args)

    category, probability = predict_ticket(model, text)

    if category == "needs_human":
        print(
            f"{category} ({probability:.2f}) "
            "- send to a support agent"
        )
    else:
        print(f"{category} ({probability:.2f})")

    return 0


def evaluation_report():

    df = pd.read_csv("data/tickets.csv")

    model, metrics, X_test, y_test = train_and_evaluate(df)

    predictions = model.predict(X_test)

    print("Evaluation Metrics:")
    print(metrics)

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=CATEGORIES
    ))

    print("\nTop 5 Words by Category:")

    for category in CATEGORIES:
        print(category, top_words(model, category))




if __name__ == "__main__":
    sys.exit(main())
