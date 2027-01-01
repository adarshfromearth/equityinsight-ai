import unittest
from unittest.mock import patch

import news_summary as news
import main

BODY = b"<article><p>Sales rose 12% because demand improved across all markets.</p>" + b"<p>Customers placed additional orders during the quarter.</p>" * 5 + b"</article>"


class NewsTests(unittest.TestCase):
    @patch.dict(news.os.environ, {"GEMINI_API_KEY": "environment"})
    @patch.object(news, "st")
    def test_key_priority(self, ui):
        ui.secrets.get.return_value = "secret"
        self.assertEqual(news.gemini_api_key(), "secret")
        ui.secrets.get.side_effect = FileNotFoundError
        self.assertEqual(news.gemini_api_key(), "environment")
        del news.os.environ["GEMINI_API_KEY"]
        self.assertFalse(news.gemini_api_key())

    def test_coverage(self):
        pages = {"a": BODY, "b": BODY + b"<div>Subscribe to continue reading</div>",
                 "c": b"<nav>" + BODY + b"</nav><p>Short story</p>"}
        rows = [dict(url=k, title="Company update " + k, summary="Revenue rose 5% in region " + k)
                for k in pages]
        with patch.object(news, "download", side_effect=pages.get), patch.object(news, "gemini_api_key", return_value=""):
            result = news.summarize_news_articles("A", rows)
            tone, bullets = result["tone"], result["bullets"]
            self.assertIn("1 full article & 2 headline previews", result["coverage_note"])
        self.assertEqual(tone, "Positive")
        self.assertIn("Sales rose 12%", bullets[0])
        self.assertIn("region b", bullets[1])
        self.assertIn("region c", bullets[2])

    def test_timeout(self):
        with patch.object(news, "download", side_effect=TimeoutError):
            with patch.object(news, "gemini_api_key", return_value=""):
                result = news.summarize_news_articles("A", [dict(title="Profits fell")])
            self.assertEqual(result["tone"], "Negative")
            self.assertEqual(result["bullets"], ["Profits fell"])
            self.assertIn("Basic summary (AI unavailable)", result["coverage_note"])

    @patch.object(news, "gemini_api_key", return_value="test")
    @patch.object(news, "download", return_value=b"")
    @patch("google.genai.Client")
    def test_gemini(self, client, download, key):
        generate = client.return_value.__enter__.return_value.models.generate_content
        rows = [dict(title=k, summary="Preview " + k) for k in "abcd"]
        generate.return_value.text = '{"tone":"Mixed","bullets":["one","two","three"]}'
        result = news.summarize_news_articles("ABC", rows)
        self.assertEqual(result["source"], "gemini")
        self.assertEqual(download.call_count, 3)
        self.assertEqual(generate.call_args.kwargs["model"], "gemini-3.5-flash-lite")
        self.assertIn("Preview a", generate.call_args.kwargs["contents"])
        generate.side_effect = RuntimeError("429")
        self.assertEqual(news.summarize_news_articles("ABC", rows)["source"], "basic")

    def test_session(self):
        rows = [dict(url=k, title=k) for k in "abc"]
        with patch.object(main, "st") as ui, patch.object(main, "summarize_news_articles") as generate:
            ui.session_state = {}
            generate.return_value = dict(tone="Mixed", bullets=["<example>"], coverage_note="Preview")
            ui.button.return_value = False
            main.latest_news("A", [])
            ui.button.assert_not_called()  # Nothing to summarize, so no button.
            main.latest_news("A", rows)
            generate.assert_not_called()
            for click in (True, False, True):
                ui.button.return_value = click
                main.latest_news("A", rows)
            generate.assert_called_once()
            ui.spinner.assert_called_once_with("Summarizing the latest news...")
            summary = next(call.args[0] for call in ui.html.call_args_list if 'class="news-summary"' in call.args[0])
            self.assertIn("&lt;example&gt;", summary)
            main.latest_news("B", rows)
            main.latest_news("A", rows[::-1])
            self.assertEqual(generate.call_count, 3)


class FilingTranslationTests(unittest.TestCase):
    @patch.object(news, "gemini_json")
    @patch.object(news, "gemini_api_key")
    def test_fallback(self, key, generate):
        risks = ["• U.S. sales may decline. Details follow."] * 5
        key.return_value = ""
        result = news.translate_10k_changes("A", risks, [])
        generate.assert_not_called()
        self.assertEqual(result["risk_points"], [{"summary": "U.S. sales may decline."}] * 4)
        key.return_value = "test"
        generate.side_effect = RuntimeError("429")
        self.assertEqual(news.translate_10k_changes("A", risks, []), result)
        self.assertEqual(result["source"], "fallback")

    @patch.object(news, "gemini_api_key", return_value="test")
    @patch.object(news, "gemini_json")
    def test_response_validation(self, generate, key):
        generate.return_value = [dict(index=0, headline="Supply", summary="Delays possible."),
                                 dict(index=1, headline="Sales", summary="Sales may grow.")]
        args = ("A", ["Supply may be delayed."], ["We may grow sales."])
        result = news.translate_10k_changes(*args)
        self.assertEqual(result["source"], "gemini")
        self.assertEqual(result["opportunity_points"][0]["headline"], "Sales")
        generate.return_value[1]["summary"] = "Sales may grow 50%."
        self.assertEqual(news.translate_10k_changes(*args)["source"], "fallback")
        generate.return_value.pop()
        self.assertEqual(news.translate_10k_changes(*args)["source"], "fallback")

    @patch.object(main, "st")
    @patch.object(main, "translate_10k_changes")
    def test_session(self, translate, ui):
        ui.session_state = {}
        ui.toggle.return_value = False
        ui.button.return_value = False
        card = dict(full_excerpt="Plan", summary="Original")
        scan = dict(top_risks=[], top_opportunities=[card], changes=[], filings=[dict(url="a")])
        translate.return_value = dict(source="gemini", risk_points=[],
                                      opportunity_points=[dict(summary="Translation")])
        main.filing_translation("A", scan)
        translate.assert_not_called()
        for click in (True, False, True):
            ui.button.return_value = click
            _, bets = main.filing_translation("A", scan)
            self.assertEqual(bets[0]["summary"], "Translation")
        translate.assert_called_once_with("A", [], ["Plan"])
        ui.spinner.assert_called_once_with("Translating filing jargon...")
        ui.toggle.return_value = True
        self.assertEqual(main.filing_translation("A", scan)[1][0]["summary"], "Original")
        main.filing_translation("B", scan)
        card["full_excerpt"] = "New plan"
        main.filing_translation("A", scan)
        self.assertEqual(translate.call_count, 3)

    @patch.object(main, "st")
    @patch.object(main, "translate_10k_changes")
    def test_failed_translation_can_be_retried(self, translate, ui):
        ui.session_state = {}
        ui.toggle.return_value = False
        card = dict(full_excerpt="Plan", summary="Original")
        scan = dict(top_risks=[], top_opportunities=[card], changes=[], filings=[dict(url="a")])
        failed, done = (dict(source=source, risk_points=[], opportunity_points=[dict(summary=text)])
                        for source, text in (("fallback", "Excerpt"), ("gemini", "Translation")))
        translate.side_effect = [failed, done]
        # Only a click tries again, and a finished translation is never requested twice.
        for click, text, calls in ((True, "Excerpt", 1), (False, "Excerpt", 1),
                                   (True, "Translation", 2), (True, "Translation", 2)):
            ui.button.return_value = click
            self.assertEqual(main.filing_translation("A", scan)[1][0]["summary"], text)
            self.assertEqual(translate.call_count, calls)
