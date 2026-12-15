"""Baseline for comparison: TF-IDF over 1-3 word phrases (scikit-learn)."""
import csv
from pathlib import Path

from preprocessing import clean_text

DATA = Path(__file__).parent / "data" / "evaluation.csv"


def corpus():
    """The other texts that IDF is calculated against."""
    if not DATA.exists():
        return []
    with open(DATA, encoding="utf-8-sig", newline="") as f:
        return [clean_text(row["text"]) for row in csv.DictReader(f) if row["text"]]


def extract_tfidf(text, top_n=5):
    from sklearn.feature_extraction.text import TfidfVectorizer
    text = clean_text(text)
    if not text:
        return []
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 3))
    try:
        vectorizer.fit([text] + corpus())
    except ValueError:  # only stop words
        return []
    weights = vectorizer.transform([text]).toarray()[0]
    terms = vectorizer.get_feature_names_out()
    order = sorted(range(len(terms)), key=lambda i: (-weights[i], -len(terms[i])))
    chosen, used = [], set()
    for i in order:
        words = set(terms[i].split())
        if weights[i] > 0 and not words & used:
            chosen.append(terms[i])
            used |= words
        if len(chosen) == top_n:
            break
    for i in order:  # not enough separate topics: allow overlapping phrases
        if len(chosen) >= top_n:
            break
        if weights[i] > 0 and terms[i] not in chosen:
            chosen.append(terms[i])
    return chosen
