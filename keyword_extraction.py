"""N-gram detection, keyword ranking and opinion phrases."""
import math
from collections import Counter

from wordfreq import zipf_frequency

from preprocessing import is_content, normalize, parse, count_words

OPINION_VERBS = {"love", "like", "adore", "enjoy", "prefer", "hate", "dislike",
                 "detest", "support", "oppose", "avoid", "want", "need", "fear", "trust"}
GENERIC = {"thing", "way", "lot", "people", "time", "year", "day", "example", "kind",
           "part", "number", "good", "new", "many", "different", "important"}
NOUNS = {"NOUN", "PROPN"}
SHORT_TEXT = 60
MAX_TAGS = 12


def noun_runs(doc):
    """Yield groups of neighbouring content words that end in a noun."""
    run = []
    for token in list(doc) + [None]:
        if token is not None and is_content(token):
            run.append(token)
        elif token is not None and token.text == "-" and run:
            continue
        else:
            while run and run[-1].pos_ not in NOUNS:
                run.pop()
            if run:
                yield run
            run = []


def collect(doc):
    """Count every 1-, 2- and 3-word phrase."""
    counts, alone, first, surfaces = Counter(), Counter(), {}, {}
    for run in noun_runs(doc):
        for i in range(len(run)):
            for j in range(i + 1, min(i + 3, len(run)) + 1):
                gram = run[i:j]
                if gram[-1].pos_ not in NOUNS:
                    continue
                key = tuple(normalize(t) for t in gram)
                counts[key] += 1
                first.setdefault(key, gram[0].i)
                surfaces.setdefault(key, Counter())[" ".join(t.text for t in gram)] += 1
                if len(run) == 1:
                    alone[key] += 1
    return counts, alone, first, surfaces


def merge_acronyms(counts, surfaces):
    """Count 'AI' together with 'artificial intelligence'."""
    for short in [k for k in list(counts) if len(k) == 1]:
        word = surfaces[short].most_common(1)[0][0]
        if not (word.isupper() and 2 <= len(word) <= 5):
            continue
        for full in list(counts):
            if len(full) == len(word) and "".join(w[0] for w in full) == word.lower():
                counts[full] += counts.pop(short)
                break


def sentence_spread(key, sentences):
    """Share of sentences that mention the phrase: a main topic keeps returning."""
    phrase = f" {' '.join(key)} "
    hits = sum(phrase in f" {' '.join(normalize(t) for t in s)} " for s in sentences)
    return hits / max(1, len(sentences))


def score(key, count, in_opening):
    """TF-IDF idea: frequency in this text x rarity in general English."""
    rarity = sum(min(4.0, max(0.6, 7.0 - zipf_frequency(w, "en"))) for w in key) / len(key)
    bonus = {1: 1.0, 2: 1.5, 3: 1.8} if count >= 2 else {1: 1.0, 2: 1.2, 3: 1.1}
    value = count * rarity * bonus[len(key)]
    if in_opening:
        value *= 1.5  # titles and first sentences usually name the topic
    if all(w in GENERIC for w in key):
        value *= 0.3
    return value


def is_inside(small, big):
    n = len(small)
    return n < len(big) and any(big[i:i + n] == small for i in range(len(big) - n + 1))


def find_opinions(doc, counts, short):
    """'I hate dark chocolate' -> 'hate dark chocolate'."""
    found = {}
    for verb in doc:
        lemma = normalize(verb)
        if verb.pos_ != "VERB" or lemma not in OPINION_VERBS:
            continue
        negated = any(c.dep_ == "neg" for c in verb.children)
        heads = list(verb.children) + [g for c in verb.children if c.dep_ == "xcomp"
                                       for g in c.children]
        objects = [c for c in heads if c.dep_ in ("dobj", "obj")]
        objects += [x for o in objects for x in o.conjuncts]
        for obj in objects:
            if obj.pos_ not in NOUNS or not is_content(obj):
                continue
            # On long texts keep only opinions about a repeated (central) topic.
            if not short and counts[(normalize(obj),)] < 2:
                continue
            mods = [m for m in obj.lefts if m.dep_ in ("compound", "amod") and is_content(m)]
            words = (["dont"] if negated else []) + [lemma] + [normalize(t) for t in mods + [obj]]
            found[" ".join(words)] = counts[(normalize(obj),)]
    return sorted(found, key=found.get, reverse=True)


def tag_limit(doc, counts):
    """Number of hashtags grows with unique words and unique 2-3 word phrases,
    not with raw text length."""
    words = {normalize(t) for t in doc if is_content(t)}
    phrases = [k for k in counts if len(k) > 1]
    if not words:
        return 0
    return min(MAX_TAGS, math.ceil(math.sqrt(len(words) + len(phrases))) + 1)


def extract_keywords(text, top_n=None):
    if not text or not text.strip():
        return []
    doc = parse(text)
    counts, alone, first, surfaces = collect(doc)
    merge_acronyms(counts, surfaces)
    short = count_words(text) <= SHORT_TEXT
    limit = tag_limit(doc, counts) if top_n is None else top_n
    sentences = list(doc.sents)
    opening = sentences[0].end if sentences else 0

    scores = {k: score(k, c, first[k] < opening) for k, c in counts.items()}
    names = {normalize(t) for t in doc if t.pos_ == "PROPN"}
    for key in scores:
        if len(sentences) > 1:
            scores[key] *= 1 + sentence_spread(key, sentences)
        if any(w in names for w in key):
            scores[key] *= 1.2  # names are usually what a text is about
    opinions = find_opinions(doc, counts, short)
    result = opinions[:limit if short else limit // 3]

    result += select(scores, counts, alone, surfaces, limit - len(result), explicit=top_n is not None)
    return result[:limit]


def select(scores, counts, alone, surfaces, room, explicit):
    """Pick the best phrases. With an explicit number the rules are relaxed step
    by step until that many phrases are found, or the text has no more."""
    chosen, used, picked = [], Counter(), []
    best = max(scores.values(), default=0)
    for level in ((0, 1, 2) if explicit else (0,)):
        for key in sorted(scores, key=scores.get, reverse=True):
            if len(picked) >= room:
                return picked
            if key in chosen:
                continue
            # A word that only ever appears inside a phrase ('chocolate') is skipped.
            if (level < 2 and len(key) == 1 and counts[key] < 3 and not alone[key]
                    and any(is_inside(key, o) for o in counts)):
                continue
            if level < 2 and any((is_inside(key, s) and counts[key] <= 1.5 * counts[s]) or
                                 (is_inside(s, key) and counts[key] < 2) for s in chosen):
                continue
            if level < 2 and any(used[w] >= 2 + level for w in key):
                continue
            if level == 0 and len(picked) >= 3 and scores[key] < 0.2 * best:
                break
            chosen.append(key)
            used.update(key)
            picked.append(surfaces[key].most_common(1)[0][0])
    return picked
