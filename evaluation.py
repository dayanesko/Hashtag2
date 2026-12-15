"""Compare the methods on data/evaluation.csv (columns: text, reference, topic)."""
import csv
import re
import time
from pathlib import Path

from keyword_extraction_tfidf import DATA
from pipeline import run

WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+")


def metrics(found, expected):
    """Strict precision, recall and F1: whole hashtags must match (capitals ignored)."""
    found = {t.casefold() for t in found}
    expected = {t.casefold() for t in expected}
    tp = len(found & expected)
    precision = tp / len(found) if found else 0.0
    recall = tp / len(expected) if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return precision, recall, f1


def coverage(found, expected):
    """Soft recall: a reference hashtag counts as covered when a generated hashtag
    contains a word with the same first five letters as its last word."""
    stems = {w.lower()[:5] for t in found for w in WORD.findall(t)}
    exact = {t.casefold() for t in found}
    hits = sum(t.casefold() in exact or (WORD.findall(t) and WORD.findall(t)[-1].lower()[:5] in stems)
               for t in expected)
    return hits / len(expected) if expected else 0.0


def load_rows():
    with open(DATA, encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["text"] and r["reference"]]


def evaluate(rows, method, limit=5):
    """Average strict P/R/F1, soft coverage and time per text, with a per-text table."""
    table, totals = [], [0.0] * 5
    for row in rows:
        start = time.perf_counter()
        tags = run(row["text"], method, limit)["hashtags"]
        seconds = time.perf_counter() - start
        reference = row["reference"].split()
        p, r, f1 = metrics(tags, reference)
        cov = coverage(tags, reference)
        table.append({"topic": row.get("topic", ""), "hashtags": " ".join(tags),
                      "precision": p, "recall": r, "f1": f1, "coverage": cov})
        totals = [a + b for a, b in zip(totals, (p, r, f1, cov, seconds))]
    names = ("precision", "recall", "f1", "coverage", "seconds")
    return dict(zip(names, (t / len(rows) for t in totals))), table


def main():
    rows = load_rows()
    if not rows:
        print("Add texts and reference hashtags to data/evaluation.csv first.")
        return
    averages = {}
    for method in ("grammar", "tfidf"):
        avg, _ = evaluate(rows, method)
        averages[method] = [avg["precision"], avg["recall"], avg["f1"], avg["coverage"]]
        print(f"{method}: precision {avg['precision']:.2f}  recall {avg['recall']:.2f}  "
              f"F1 {avg['f1']:.2f}  coverage {avg['coverage']:.2f}  time {avg['seconds']:.3f}s")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for offset, (method, values) in zip((-0.2, 0.2), averages.items()):
        plt.bar([i + offset for i in range(4)], values, 0.4, label=method)
    plt.xticks(range(4), ["Precision", "Recall", "F1", "Coverage"])
    plt.ylim(0, 1)
    plt.legend()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/performance_comparison.png", dpi=150)


if __name__ == "__main__":
    main()
