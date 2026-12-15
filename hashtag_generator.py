"""Format extracted keywords into readable, unique hashtags."""
import re


def generate_hashtags(keywords, max_hashtags=None):
    """Return unique hashtags in keyword order, optionally limited."""
    if max_hashtags is not None and max_hashtags < 0:
        raise ValueError("max_hashtags must be non-negative")
    hashtags, seen = [], set()
    for keyword in keywords:
        if max_hashtags is not None and len(hashtags) >= max_hashtags:
            break
        if not isinstance(keyword, str):
            continue
        words = re.findall(r"[^\W_]+", keyword)
        hashtag = "#" + "".join(w[:1].upper() + w[1:] for w in words)
        if words and hashtag.casefold() not in seen:
            seen.add(hashtag.casefold())
            hashtags.append(hashtag)
    return hashtags
