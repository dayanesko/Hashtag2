"""Text cleaning, tokenization, stop-word removal and lemmatization."""
import re
from functools import lru_cache

MAX_WORDS = 500  # recommended limit; longer texts get a warning


@lru_cache(maxsize=1)
def get_nlp():
    import spacy
    return spacy.load("en_core_web_sm")


def clean_text(text):
    """Remove URLs, e-mails and @mentions. Line breaks and capitals are kept
    because the language model uses them to understand the sentence."""
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")
    text = re.sub(r"<[^>]+>", " ", text.replace("’", "'"))
    letters = [c for c in text if c.isalpha()]
    if len(letters) > 20 and sum(c.isupper() for c in letters) / len(letters) > 0.7:
        text = text.lower()  # ALL-CAPS text confuses the tagger
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+|@\w+", " ", text)
    return re.sub(r"[ \t]+", " ", text.replace("#", " ")).strip()


def count_words(text):
    return len(re.findall(r"\w+(?:['-]\w+)*", clean_text(text)))


def parse(text):
    return get_nlp()(clean_text(text))


def normalize(token):
    """Lemma in lower case, so 'student' and 'students' are counted together."""
    return token.lemma_.lower()


def is_content(token):
    """A noun, proper noun or adjective that is not a stop word."""
    return (token.pos_ in {"NOUN", "PROPN", "ADJ"} and not token.is_stop
            and token.ent_type_ not in {"DATE", "TIME", "CARDINAL", "ORDINAL",
                                        "PERCENT", "MONEY", "QUANTITY"}
            and len(token.text) > 1 and any(c.isalpha() for c in token.text))


def preprocess_text(text):
    """List of lemmas without stop words and punctuation."""
    return [normalize(t) for t in parse(text)
            if not (t.is_stop or t.is_punct or t.is_space) and len(t.text) > 1]


def is_english(text):
    """False when most letters are not Latin (the model supports English only)."""
    letters = [c for c in text if c.isalpha()]
    return not letters or sum(c.isascii() for c in letters) / len(letters) >= 0.6
