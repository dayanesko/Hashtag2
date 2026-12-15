import unittest

from hashtag_generator import generate_hashtags
from pipeline import run


class FormattingTests(unittest.TestCase):
    def test_phrase_duplicates_and_limit(self):
        self.assertEqual(generate_hashtags(["AI", "ai", "machine learning"], 2),
                         ["#AI", "#MachineLearning"])

    def test_empty_and_punctuation(self):
        self.assertEqual(generate_hashtags(["", "!!!", "social-media"]), ["#SocialMedia"])


class PipelineTests(unittest.TestCase):
    def test_opinions_stay_separate(self):
        tags = run("I love white chocolate, but I hate dark chocolate.")["hashtags"]
        for tag in ["#LoveWhiteChocolate", "#HateDarkChocolate",
                    "#WhiteChocolate", "#DarkChocolate"]:
            self.assertIn(tag, tags)

    def test_repetition_gives_few_tags(self):
        self.assertLessEqual(len(run("Cats. " * 100)["hashtags"]), 2)

    def test_long_text_warns(self):
        self.assertIsNotNone(run("Solar energy is clean. " * 150)["warning"])

    def test_requested_number_is_respected(self):
        text = ("The astronomer observed a distant galaxy with a powerful telescope while the "
                "engineer repaired a broken satellite. The teacher explained volcanoes, glaciers, "
                "rivers, deserts and forests to curious students.")
        for n in (3, 9, 12):
            result = run(text, "grammar", n)
            self.assertEqual(len(result["hashtags"]), n)
            self.assertIsNone(result["notice"])

    def test_notice_when_text_too_poor(self):
        result = run("Cats.", "grammar", 9)
        self.assertLess(len(result["hashtags"]), 9)
        self.assertIsNotNone(result["notice"])

    def test_tricky_input_does_not_crash(self):
        for text in ["!!! ??? ...", "the and of", "12345 67890", "😀😀😀", "Привет, мир!",
                     "I don't love dark chocolate.", "COVID-19 and 5G in 2020", "a" * 5000]:
            for method in ("grammar", "tfidf"):
                self.assertIsInstance(run(text, method, 5)["hashtags"], list)

    def test_more_than_twelve_warns_and_thirty_is_the_limit(self):
        self.assertIn("above the automatic maximum", run("Solar energy and wind power.", "grammar", 15)["warning"])
        with self.assertRaises(ValueError):
            run("Solar energy.", "grammar", 31)

    def test_non_english_and_caps(self):
        self.assertEqual(run("Искусственный интеллект меняет образование.")["hashtags"], [])
        self.assertIn("English only", run("Искусственный интеллект меняет образование.")["notice"])
        self.assertIsInstance(run("CLIMATE CHANGE IS DAMAGING COASTAL CITIES. " * 3)["hashtags"], list)

    def test_html_and_links(self):
        tags = run("<p>Visit https://example.com for NASA telescope news.</p>")["hashtags"]
        self.assertFalse(any("http" in t.lower() or "<" in t for t in tags))

    def test_empty(self):
        self.assertEqual(run("")["hashtags"], [])


if __name__ == "__main__":
    unittest.main()
