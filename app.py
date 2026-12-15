import html
import math

import pandas as pd
import streamlit as st

import content as c
from pipeline import HARD_MAX, MAX_TAGS, run
from preprocessing import preprocess_text

st.set_page_config(page_title="Automatic Hashtag Generator", page_icon="#️⃣")
st.markdown(c.CSS, unsafe_allow_html=True)


def chips(tags):
    st.markdown('<div class="chips">' + "".join(f'<span class="chip">{html.escape(t)}</span>' for t in tags) + "</div>",
                unsafe_allow_html=True)


def status(n):
    if n > HARD_MAX:
        st.error(f"Error: the maximum is {HARD_MAX} hashtags.")
    elif n > MAX_TAGS:
        st.warning("Allowed, with a warning: weaker hashtags may overlap or repeat earlier ideas.")
    else:
        st.success("Recommended")


home, try_it, theory, evaluation, team = st.tabs(["Home", "Try it", "Theory", "Evaluation", "Team"])

with home:
    st.markdown('<div class="eyebrow">Introduction to Natural Language Processing</div>'
                '<div class="hero">Hashtags that name the topic.</div>', unsafe_allow_html=True)
    st.write("Paste an English text and get hashtags built from its most important words and phrases. "
             "No generative AI: just grammar analysis, phrase counting and ranking.")
    st.markdown(f"> “{c.HERO_TEXT}”")
    chips(c.HERO_TAGS)
    st.caption("Opinions stay attached to the right thing, so “hate dark chocolate” never turns into “hate chocolate”.")

    st.header("How it works")
    for row in (c.STEPS[:3], c.STEPS[3:]):
        for col, (title, text) in zip(st.columns(3), row):
            n = c.STEPS.index((title, text)) + 1
            col.markdown(f'<div class="card"><div class="n">{n}</div><b>{title}</b><br>{text}</div>',
                         unsafe_allow_html=True)

    st.header("How many hashtags?")
    st.write("The number depends on how many different ideas a text contains, not on how long it is. "
             "A long text that repeats one word gets few hashtags.")
    words = st.slider("Unique content words", 0, 250, 40)
    phrases = st.slider("Unique 2–3 word phrases", 0, 250, 25)
    n = 0 if words == 0 else min(MAX_TAGS, math.ceil(math.sqrt(words + phrases)) + 1)
    st.markdown(f'<div class="big">{n}</div>hashtags (automatic maximum {MAX_TAGS})', unsafe_allow_html=True)
    st.progress(n / MAX_TAGS)
    st.caption("hashtags = min(12, ⌈√(words + phrases)⌉ + 1). Texts over 500 words still work, with a warning.")

    st.header("Why is the automatic maximum 12?")
    st.write(c.WHY_12)
    st.write(c.WHY_12_MORE)
    status(st.slider("Requested hashtags", 1, 40, 12))

with try_it:
    st.header("Try it, and try to break it")
    st.write("Load a tricky example or one of the 20 evaluation texts, or paste your own text.")
    examples = {**c.TRICKY, **c.samples()}

    def load():
        if st.session_state.example != "—":
            st.session_state.txt = examples[st.session_state.example]

    st.selectbox("Load an example", ["—", *examples], key="example", on_change=load)
    text = st.text_area("Your text", key="txt", height=240, placeholder="Paste an English text here…")
    method = st.radio("Method", ["grammar", "tfidf"], horizontal=True,
                      format_func={"grammar": "Grammatical analysis", "tfidf": "TF-IDF baseline"}.get)
    limit = st.slider("Number of hashtags (0 = automatic)", 0, 40, 0)
    if limit:
        status(limit)
    if st.button("Generate hashtags", type="primary"):
        if not text.strip():
            st.info("Paste some text first.")
        else:
            try:
                result = run(text, method, limit or None)
            except ValueError as error:
                st.error(str(error))
                st.stop()
            for key, show in (("warning", st.warning), ("notice", st.info)):
                if result[key]:
                    show(result[key])
            if result["hashtags"]:
                chips(result["hashtags"])
                st.code(" ".join(result["hashtags"]), language=None)
                st.caption(f"{len(result['hashtags'])} hashtags from {result['words']} words")
            elif not result["notice"]:
                st.info("No hashtags found. Try a longer, more descriptive text.")
            with st.expander("Preprocessing result"):
                st.write(preprocess_text(text) if result["notice"] is None or result["hashtags"] else [])

with theory:
    st.header("Theory")
    for title, text in c.THEORY:
        with st.expander(title):
            st.write(text)
    st.latex(r"Precision=\frac{TP}{TP+FP}\quad Recall=\frac{TP}{TP+FN}\quad F1=2\cdot\frac{P\cdot R}{P+R}")

with evaluation:
    st.header("Evaluation")
    st.write("20 English texts on five topics, four texts each. Each text has 10 reference hashtags written "
             "independently of the program’s output. Evaluation uses strict matching, soft relevance "
             "(is the hashtag on topic?) and coverage (is each reference idea represented?).")
    try:
        table = pd.read_csv("results/previous_evaluation.csv", encoding="utf-8-sig")
        a, b, c3, d = st.columns(4)
        a.metric("Soft precision", f"{table.soft_precision.mean():.0%}")
        b.metric("Coverage", f"{table.concept_coverage.mean():.0%}")
        c3.metric("Soft F1", f"{table.soft_f1.mean():.2f}")
        d.metric("Strict F1", f"{table.strict_f1.mean():.2f}")
        st.caption(f"Results for the version tested before the latest improvements: {table.generated_count.mean():.1f} "
                   "hashtags per text on average. Coverage is capped because 10 references are compared with fewer hashtags.")
        st.dataframe(table[["id", "topic", "generated_count", "relevant_count", "soft_precision",
                            "concept_coverage", "soft_f1", "strict_f1", "generated"]], hide_index=True)
    except FileNotFoundError:
        st.info("Run the evaluation to create results.")
    if st.button("Run live evaluation on all 20 texts (both methods, 5 hashtags)"):
        from evaluation import evaluate, load_rows
        rows = load_rows()
        out = {}
        for m in ("grammar", "tfidf"):
            avg, _ = evaluate(rows, m)
            out[m] = avg
        st.dataframe(pd.DataFrame(out).T.rename(columns={"seconds": "seconds per text"}))

with team:
    st.header("Team")
    for col, (name, role) in zip(st.columns(3), c.TEAM):
        col.markdown(f'<div class="card"><b>{name}</b><br>{role}</div>', unsafe_allow_html=True)
    st.subheader("Run it")
    st.code("pip install -r requirements.txt\nstreamlit run app.py\npython -m unittest -v", language="bash")
    st.caption("Python 3.10–3.12. English only. Introduction to Natural Language Processing.")
