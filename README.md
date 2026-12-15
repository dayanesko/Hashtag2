# Automatic hashtag generator

## Requirements
Python 3.10–3.12 and an internet connection for installation.

## Run
    pip install -r requirements.txt
    streamlit run app.py          # web interface
    python pipeline.py            # terminal version
    python -m unittest -v         # tests

## Interface
`streamlit run app.py` opens five tabs: Home (how it works, hashtag count calculator, why 12),
Try it (tricky examples and the 20 sample texts), Theory, Evaluation and Team.

## Evaluation
`data/evaluation.csv` holds 20 texts with 10 reference hashtags each (prepared with AI
assistance; review and edit them with your team). Then run `python evaluation.py`. It prints
precision, recall, F1 and time per method and saves a chart in `results/`.
Matching is exact (ignoring capitals), so also rate relevance by hand (1–5).

## Online demo
Upload the files to GitHub, then on share.streamlit.io create an app from the
repository with `app.py` as the main file.

## How it works
Cleaning → spaCy tokenization and lemmatization → 1–3 word phrases → ranking →
opinion phrases → hashtags.

- Ranking is a TF-IDF-style score: count in the text × rarity in general English
  (from `wordfreq`), with bonuses for repeated phrases and the opening sentence.
- Hashtag count: ceil(√(unique words + unique 2–3 word phrases)) + 1, at most 12.
- Over 500 words the text is still processed, with a warning.
- Why 12? It is a design choice: the count grows with a square root, and after the
  strong phrases are used, extra hashtags overlap or repeat earlier ideas. You may
  request up to 30; above 12 you get a warning, above 30 an error.
- English only: other languages return a message. ALL-CAPS text is lower-cased first;
  HTML tags are removed.

## Changes from the proposal
spaCy replaces NLTK, and the main method uses wordfreq-based rarity.
scikit-learn TF-IDF is included as a baseline for comparison. pandas is not used.

## Limitations
English only. Sarcasm, pronouns ("I hate it") and opinions without a listed verb
("it is awful") are not detected.

`results/previous_evaluation.csv` contains the manual evaluation of the earlier version's output.
