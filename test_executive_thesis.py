import unittest
from unittest.mock import patch

import analyzer
import main
import news_summary


def snapshot(upside=20, margin=12, growth=10, debt=0.5):
    fair = None if upside is None else 100 + upside
    return dict(ticker="DEMO", name="Acme Inc.", currency="USD",
                business_profile="Acme Inc. designs, manufactures, and sells trucks. Its offices are in Ohio.",
                headline=dict(price=100, fair=fair, upside=upside,
                              valuation_gap_pct=None if upside is None else upside / 100),
                canonical_metrics={"Net Margin (%)": margin, "current_net_margin": margin, "Rev Growth YoY (%)": growth,
                                   "Debt / Equity": debt, "current_price": 100, "estimated_fair_value": fair})


class ThesisTests(unittest.TestCase):
    def test_compact_thesis_amounts(self):
        data = snapshot()
        metrics = data["canonical_metrics"]
        metrics.update(current_fcf=127006000000, market_cap=3.4e12, revenue=450.2e6,
                       total_debt=21e9, total_cash=7e9)
        thesis = analyzer.build_executive_thesis(data)
        facts = news_summary.thesis_facts("DEMO", thesis, metrics)
        self.assertIn("$127.0B", " ".join(thesis["thesis_lines"]))
        self.assertEqual([facts[k] for k in ("current_fcf", "market_cap", "revenue", "total_debt", "total_cash")],
                         ["$127.0B", "$3.4T", "$450.2M", "$21.0B", "$7.0B"])
        self.assertEqual(news_summary.compact_dollars("-$127,006,000,000"), "-$127.0B")
        self.assertNotEqual(news_summary._pitch_numbers("$127.0B"), news_summary._pitch_numbers("$127.0M"))

    def test_thresholds(self):
        for upside, stance in [(10, "BUY"), (9.99, "HOLD"), (-9.99, "HOLD"),
                               (-10, "SELL"), (151, "HOLD"), (None, "HOLD")]:
            thesis = analyzer.build_executive_thesis(snapshot(upside))
            self.assertEqual(thesis["stance"], stance)
            self.assertEqual(thesis["upside_pct"], upside)
            self.assertTrue(thesis["thesis_lines"][0].startswith(f"{stance}: Acme Inc."))
            self.assertTrue(thesis["thesis_lines"][-1].startswith(f"Bottom line: {stance}"))
        self.assertEqual(analyzer.build_executive_thesis(snapshot(debt=3))["stance"], "HOLD")
        self.assertEqual(analyzer.build_executive_thesis(snapshot(0, -4, -5))["stance"], "SELL")

    @patch.object(news_summary, "gemini_api_key")
    @patch.object(news_summary, "gemini_json")
    def test_polish(self, api, key):
        data = snapshot()
        thesis = analyzer.build_executive_thesis(data)
        args = ("DEMO", thesis, data["canonical_metrics"])
        original = thesis["thesis_lines"]
        key.return_value = ""
        self.assertEqual(news_summary.polish_executive_thesis(*args)["text"], " ".join(original))
        api.assert_not_called()
        key.return_value = "test"
        pitch = ("Acme’s 20% upside supports a BUY at $100 against $120 fair value. "
                 "The truck maker grew sales 10% while earning a 12% net margin. "
                 "Continued growth could close that gap, but weaker demand could stall it.")
        api.return_value = {"text": pitch}
        result = news_summary.polish_executive_thesis(*args)
        self.assertEqual(result["source"], "ai")
        self.assertEqual(result["text"], pitch)
        prompt = api.call_args.args[1]
        self.assertIn(data["business_profile"], prompt)
        self.assertIn(thesis["conviction_label"], prompt)
        self.assertNotIn(original[1], prompt)
        for old, new in (("BUY", "SELL"), ("10%", "90%"), ("upside", "downside")):
            api.return_value = {"text": pitch.replace(old, new)}
            self.assertEqual(news_summary.polish_executive_thesis(*args)["text"], " ".join(original))
        api.return_value = None
        self.assertIn("empty", news_summary.polish_executive_thesis(*args)["error_message"])
        error = RuntimeError("sensitive detail")
        error.code = 429
        api.side_effect = error
        failed = news_summary.polish_executive_thesis(*args)
        self.assertEqual(failed["source"], "fallback")
        self.assertIn("rate limit", failed["error_message"])
        self.assertNotIn("sensitive", failed["error_message"])

    @patch.object(main, "st")
    @patch.object(main, "polish_executive_thesis")
    def test_click_and_refresh(self, polish, ui):
        ui.session_state = {}
        ui.empty.return_value.button.return_value = False
        main.executive_thesis(snapshot())
        polish.assert_not_called()
        polish.side_effect = [
            dict(text="Original", source="fallback", error_message="Please retry."),
            dict(text="Cached pitch", source="ai", error_message=""),
        ]
        ui.empty.return_value.button.return_value = True
        main.executive_thesis(snapshot())
        ui.empty.return_value.caption.assert_called_once_with("AI polish unavailable: Please retry.")
        for clicked in (True, False, True):
            ui.empty.return_value.button.return_value = clicked
            main.executive_thesis(snapshot())
        self.assertEqual(polish.call_count, 2)
        self.assertIn("AI Polished", ui.empty.return_value.html.call_args.args[0])
        self.assertIn("Cached pitch", ui.empty.return_value.html.call_args.args[0])
        ui.empty.return_value.button.return_value = False
        main.executive_thesis(snapshot(30))
        html = ui.empty.return_value.html.call_args.args[0]
        self.assertIn("$130.00", html)
        self.assertNotIn("Cached pitch", html)
        self.assertEqual(polish.call_count, 2)

    @patch.object(main, "st")
    @patch.object(main, "polish_executive_thesis")
    def test_metric_refresh(self, polish, ui):
        data = snapshot()
        ui.session_state = {}
        ui.empty.return_value.button.return_value = True
        polish.return_value = dict(text="New opening. New argument. New conclusion.", source="ai", error_message="")
        main.executive_thesis(data)
        html = ui.empty.return_value.html.call_args.args[0]
        self.assertIn(polish.return_value["text"], html)
        self.assertIn("AI Polished", html)
        self.assertNotIn(data["business_profile"].split(" Its")[0], html)
        ui.empty.return_value.button.return_value = False
        data["canonical_metrics"]["ROE (%)"] = 18
        main.executive_thesis(data)
        self.assertNotIn("AI Polished", ui.empty.return_value.html.call_args.args[0])
        polish.assert_called_once()
