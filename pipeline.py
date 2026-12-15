"""Joins the three modules. Run `python pipeline.py` for the terminal version."""
from preprocessing import MAX_WORDS, count_words, is_english
from keyword_extraction import MAX_TAGS, extract_keywords
from keyword_extraction_tfidf import extract_tfidf
from hashtag_generator import generate_hashtags

HARD_MAX = 30          # most hashtags a user may request
MAX_PROCESSED = 20000  # words analysed, to keep the program fast


def run(text, method="grammar", limit=None):
    """limit=None means automatic (at most MAX_TAGS). A limit above MAX_TAGS gives
    a warning; above HARD_MAX it raises ValueError."""
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")
    if limit is not None and not 0 <= limit <= HARD_MAX:
        raise ValueError(f"The number of hashtags must be between 1 and {HARD_MAX}.")
    words = count_words(text)
    result = {"hashtags": [], "notice": None, "warning": None, "words": words}
    if not is_english(text):
        result["notice"] = "This tool supports English only. The text looks like another language."
        return result
    warnings = []
    if words > MAX_WORDS:
        warnings.append(f"The text has {words} words. The recommended maximum is {MAX_WORDS}, "
                        "so results may be less accurate.")
    if words > MAX_PROCESSED:
        text = " ".join(text.split()[:MAX_PROCESSED])
        warnings.append(f"Only the first {MAX_PROCESSED} words were analysed.")
    if limit and limit > MAX_TAGS:
        warnings.append(f"More than {MAX_TAGS} hashtags is above the automatic maximum, "
                        "so the weaker ones may overlap or repeat earlier ideas.")
    result["warning"] = " ".join(warnings) or None
    keywords = extract_tfidf(text, limit or 5) if method == "tfidf" else extract_keywords(text, limit or None)
    result["hashtags"] = generate_hashtags(keywords)
    if limit and len(result["hashtags"]) < limit:
        result["notice"] = (f"You asked for {limit} hashtags, but this text only has enough "
                            f"distinct ideas for {len(result['hashtags'])}. Try a longer or more varied text.")
    return result


if __name__ == "__main__":
    while text := input("Text (empty line to quit): ").strip():
        out = run(text)
        for message in (out["warning"], out["notice"]):
            if message:
                print("Note:", message)
        print(" ".join(out["hashtags"]) or "No hashtags found.", "\n")
