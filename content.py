"""Words, examples and theory shown in the interface (same as the project website)."""
import csv
from pathlib import Path

ROOT = Path(__file__).parent
ACCENT = "#c2410c"

CSS = f"""<style>
.chips{{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}}
.chip{{background:rgba(194,65,12,.14);color:{ACCENT};border-radius:999px;padding:4px 14px;font-weight:600}}
.eyebrow{{color:{ACCENT};font-weight:600;letter-spacing:.08em;text-transform:uppercase;font-size:.8rem}}
.hero{{font:700 3rem/1.1 Georgia,serif;margin:6px 0 12px}}
.card{{border:1px solid rgba(128,128,128,.3);border-radius:14px;padding:16px 18px;height:100%}}
.card .n{{font:700 1.6rem Georgia,serif;color:{ACCENT}}}
.big{{font:700 3.2rem/1 Georgia,serif;color:{ACCENT}}}
</style>"""

HERO_TEXT = "I love white chocolate, but I hate dark chocolate."
HERO_TAGS = ["#LoveWhiteChocolate", "#HateDarkChocolate", "#WhiteChocolate", "#DarkChocolate"]

STEPS = [
    ("Clean", "Remove links, e-mails and @mentions."),
    ("Analyse", "spaCy tags each word and finds its base form, so “student” and “students” count together."),
    ("Find phrases", "All 1–3 word noun phrases, plus opinion phrases such as “love white chocolate”."),
    ("Rank", "Frequency in the text × rarity in general English, with a bonus for the opening sentence, repeated topics and names."),
    ("Remove overlap", "“climate change” replaces a one-off “global climate change”; “AI” joins “artificial intelligence”."),
    ("Format", "Capitalise, join and remove duplicates: #MachineLearning."),
]

WHY_12 = ("It is a design choice. The automatic count grows with the square root of the number of ideas, "
          "so even a long text needs few hashtags. After the strong phrases are used, extra hashtags start "
          "to overlap or repeat earlier ideas, and a short focused set is easier to read.")
WHY_12_MORE = ("You can still ask for more. Up to 12 is recommended, 13–30 is allowed with a warning, and above 30 "
               "the program refuses with an error. If the text cannot support the number you ask for, "
               "the program says how many it found.")

TRICKY = {
    "Chocolate": HERO_TEXT,
    "Repeated word": "Cats. " * 100,
    "ALL CAPS": "CLIMATE CHANGE IS DAMAGING COASTAL CITIES. RISING SEA LEVELS THREATEN MILLIONS OF PEOPLE AND GOVERNMENTS MUST INVEST IN FLOOD DEFENCES.",
    "Russian text": "Искусственный интеллект меняет образование.",
    "Only symbols": "!!! ??? ... 😀😀😀",
    "Negation": "I don’t love dark chocolate, but I never hate white chocolate.",
    "Opinion list": "I love apples, oranges and bananas, but I hate broccoli.",
    "Links and HTML": "<p>Check https://example.com and mail me@test.com about the NASA space telescope!</p>",
    "Numbers only": "12345 67890 2020",
    "Long text (600+ words)": "Solar energy is clean. Wind turbines produce power near coastal cities. Batteries store electricity for winter. " * 40,
    "Sarcasm (known limit)": "Oh great, another Monday. I just love waiting in traffic.",
}


def samples():
    """The 20 evaluation texts, as {label: text}."""
    path = ROOT / "data" / "evaluation.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {f"Sample {i:02d} · {r['topic']}": r["text"] for i, r in enumerate(csv.DictReader(f), 1) if r["text"]}


THEORY = [
    ("Tokenization", "Splitting text into units (words and punctuation). Everything else starts from tokens."),
    ("Stop words", "Very common words such as “the”, “and”, “of”. They carry little topic information, so they are ignored."),
    ("Lemmatization", "Reducing a word to its dictionary form: “students” → “student”, “studies” → “study”. It lets us count variants together."),
    ("Part-of-speech tagging", "Labelling each word as noun, verb, adjective and so on. We keep nouns, proper nouns and adjectives that end in a noun."),
    ("Dependency parsing", "Finding which word depends on which. It links “hate” to its object “dark chocolate”, and finds negation such as “don’t”."),
    ("N-grams", "Sequences of 1 (unigram), 2 (bigram) or 3 (trigram) words. Phrases like “climate change” are bigrams."),
    ("TF-IDF", "Term frequency × inverse document frequency. A word is important when it is frequent in this text but rare elsewhere. Our main method uses rarity in general English as the “elsewhere”; the TF-IDF baseline uses scikit-learn."),
    ("Named entities", "Names of people, places and organisations get a small bonus; dates, times and quantities are ignored."),
    ("Precision", "Of the hashtags we generated, how many are correct: TP / (TP + FP)."),
    ("Recall", "Of the reference hashtags, how many we found: TP / (TP + FN)."),
    ("F1-score", "The harmonic mean of precision and recall: 2 × P × R / (P + R)."),
    ("Soft evaluation", "Different hashtags can express the same idea, so besides exact matching we also judge whether a hashtag is on topic (soft precision) and whether each reference idea is covered by a generated hashtag (coverage)."),
]

TEAM = [
    ("Dayana Radnaeva", "Text preprocessing, input quality, dataset preparation."),
    ("Kamshat Kadyrova", "Keyword extraction, method comparison, error analysis."),
    ("Elizaveta Bochkareva", "Hashtag generation, interface, repository."),
]
