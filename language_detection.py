"""Language Detection (English vs Urdu) using Logistic Regression."""
import re
import urllib.request
import zipfile
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# WiLI-2018: Wikipedia paragraphs in 235 languages (we use only two)
DATA_URL = "https://zenodo.org/records/841984/files/wili-2018.zip"
DATA_DIR = Path("data")
LANGUAGES = {"eng": "English", "urd": "Urdu"}


def download_dataset():
    """Download and extract the dataset if it is not already present."""
    if (DATA_DIR / "x_train.txt").exists():
        return
    DATA_DIR.mkdir(exist_ok=True)
    zip_path = DATA_DIR / "wili-2018.zip"
    print("Downloading dataset...")
    urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(DATA_DIR)


def preprocess(text):
    """Lowercase, remove links, digits and punctuation, then tokenize."""
    text = re.sub(r"http\S+|www\.\S+", " ", text.lower())
    # \w matches letters of both English and Urdu
    tokens = re.findall(r"[^\W\d_]+", text)
    # Stopwords are kept: words like "the" or "ہے" help identify a language
    return " ".join(tokens)


def load_data(split):
    """Return English and Urdu texts and labels for 'train' or 'test'."""
    texts = (DATA_DIR / f"x_{split}.txt").read_text(encoding="utf-8").strip().split("\n")
    codes = (DATA_DIR / f"y_{split}.txt").read_text(encoding="utf-8").strip().split("\n")
    pairs = [(t, LANGUAGES[c.strip()]) for t, c in zip(texts, codes) if c.strip() in LANGUAGES]
    return [t for t, _ in pairs], [label for _, label in pairs]


def train_model(texts, labels):
    """Turn text into character n-gram counts and train Logistic Regression."""
    model = make_pipeline(
        CountVectorizer(preprocessor=preprocess, analyzer="char_wb", ngram_range=(1, 3)),
        LogisticRegression(max_iter=1000),
    )
    model.fit(texts, labels)
    return model


def main():
    download_dataset()
    train_texts, train_labels = load_data("train")
    test_texts, test_labels = load_data("test")
    model = train_model(train_texts, train_labels)

    # Evaluate on text the model has not seen
    predictions = model.predict(test_texts)
    print(f"Training samples: {len(train_texts)}, Test samples: {len(test_texts)}")
    print(f"Accuracy: {accuracy_score(test_labels, predictions):.2%}")
    print(classification_report(test_labels, predictions))
    print("Confusion matrix (English, Urdu):")
    print(confusion_matrix(test_labels, predictions, labels=["English", "Urdu"]))

    # Input handling and output
    while True:
        sentence = input("\nEnter a sentence (or 'exit'): ").strip()
        if sentence.lower() == "exit":
            break
        if not preprocess(sentence):
            print("Please enter some words.")
            continue
        print("Detected language:", model.predict([sentence])[0])


if __name__ == "__main__":
    main()
