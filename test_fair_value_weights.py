"""Offline checks for the fair value weighting rule, which must work the same for every ticker."""
from itertools import product
import math
import unittest

import analyzer
import dcf_model as model


def company(comps=None, consensus=None, price=100, **extra):
    """A healthy company whose peer estimate is exactly comps."""
    return dict(dict(ticker="ANY", name="Any Company Inc.", currency="USD", financial_currency="USD", price=price,
                     sector="Technology", industry="Computer Hardware", peers_resolved=True,
                     forward_eps=comps / 20 if comps else None, peers=[{"Ticker": "PEER", "Forward P/E": 20}],
                     analyst_targets={"mean": consensus}, comparison_metrics={"Rev Growth YoY (%)": 12},
                     financials=[dict(fiscal_date="2025-12-31", revenue=1000, net_income=200, cfo=300, capex=50,
                                      assets=1000, equity=800)]), **extra)


def blend(dcf=None, comps=None, consensus=None, price=100, **extra):
    result = model.compute_blended_fair_value(company(comps, consensus, price, **extra), dcf)
    return [round(p["weight"], 6) for p in result["components"]], result


def prepared(dcf=None, comps=None, consensus=None, price=100, **extra):
    """The stored snapshot for a company with exactly these estimates."""
    data = analyzer.prepare_snapshot(company(comps, consensus, price, **extra))
    result = model.compute_blended_fair_value(data, dcf)
    fair = result["blended_fair_value"]
    data["headline"].update(result, fair=fair, upside=result["upside_pct"],
                            valuation_gap_pct=model.valuation_gap_pct(price, fair))
    data["canonical_metrics"].update(upside=result["upside_pct"], estimated_fair_value=fair)
    return data


def stance(*estimates, **extra):
    """The stance and thesis for a company with exactly these estimates."""
    data = prepared(*estimates, **extra)
    return analyzer.thesis_stance(data), analyzer.build_executive_thesis(data)["thesis_text"]


class WeightTests(unittest.TestCase):
    def test_high_comps(self):
        weights, result = blend(100, 300, 110)
        self.assertEqual(weights, [.6, .05, .35])
        self.assertEqual(result["weight_notes"], [
            "Comps weight reduced to 5% — diverges sharply from the cash flow estimate and analyst targets"])
        self.assertAlmostEqual(result["blended_fair_value"], 113.5)

    def test_most_divergent_is_capped_even_near_a_neighbor(self):
        weights, result = blend(249.44, 508.60, 318.64, 295.04)
        self.assertEqual(weights, [.566667, .15, .283333])
        self.assertEqual(len(result["weight_notes"]), 1)

    def test_low_dcf(self):
        weights, result = blend(35, 105, 100)
        self.assertEqual(weights, [.05, .6, .35])
        self.assertEqual(len(result["weight_notes"]), 1)

    def test_nvda_pattern(self):
        # Peers are also far from both others, so the middle estimate leads without taking over.
        weights, result = blend(80.55, 461.09, 231.90, 136)
        self.assertEqual(weights, [.2, .2, .6])
        self.assertAlmostEqual(result["blended_fair_value"], .2 * 80.55 + .2 * 461.09 + .6 * 231.90)
        self.assertEqual(len(result["weight_notes"]), 2)
        self.assertEqual(result["split_note"], model.SPLIT_NOTE)
        view, text = stance(80.55, 461.09, 231.90, 136)
        self.assertEqual((view["stance"], view["conviction_label"]), ("HOLD", "Low conviction"))
        self.assertIn("rough guide", text)

    def test_consensus_outlier(self):
        for target in (300, 30):
            with self.subTest(target=target):
                weights, result = blend(100, 105, target)
                self.assertEqual(weights, [.475, .475, .05])
                self.assertTrue(result["weight_notes"][0].startswith("Consensus weight reduced to 5%"))
                self.assertEqual(len(result["weight_notes"]), 1)
        self.assertEqual(blend(100, 100, 180)[0], [.425, .425, .15])  # A mild outlier keeps more weight.

    def test_agreeing_estimates_keep_base_weights(self):
        for dcf, comps, target, expected in ((130, 125, 120, "BUY"), (75, 70, 72, "SELL"), (100, 104, 98, "HOLD")):
            with self.subTest(expected=expected):
                weights, result = blend(dcf, comps, target)
                self.assertEqual(weights, [.4, .4, .2])
                self.assertAlmostEqual(result["blended_fair_value"], .4 * dcf + .4 * comps + .2 * target)
                self.assertFalse(result["weight_notes"] or result["split_note"])
                view, _ = stance(dcf, comps, target)
                self.assertEqual(view["stance"], expected)
                self.assertNotEqual(view["conviction_label"], "Low conviction")

    def test_two_methods(self):
        self.assertEqual(blend(100, 110)[0], [.5, .5, 0])
        self.assertEqual(blend(100, None, 110)[0], [.6, 0, .4])
        self.assertEqual(blend(None, 110, 100)[0], [0, .6, .4])
        # Neither can be blamed for a wide gap, wherever the price is.
        for price in (90, 200, 320):
            weights, result = blend(None, 300, 100, price)
            self.assertEqual((weights, result["weight_notes"]), ([0, .6, .4], []))
            self.assertEqual(result["split_note"], model.SPLIT_NOTE)
        view, _ = stance(None, 300, 100, 180)
        self.assertEqual((view["stance"], view["conviction_label"]), ("HOLD", "Low conviction"))

    def test_high_peers_do_not_remove_a_lower_dcf(self):
        # Peers lift the blend over 150% above the price. Dropping the DCF would lift it further.
        weights, result = blend(489, 968, 232, 207)
        self.assertEqual(weights, [.6, .266667, .133333])
        self.assertFalse(result["is_cashflow_outlier"])
        self.assertEqual(stance(489, 968, 232, 207)[0]["stance_label"], "Stance: HOLD — low conviction, estimates are widely split")
        # A DCF that is itself too far above the price is still excluded.
        self.assertTrue(blend(300, 105, 100)[1]["is_cashflow_outlier"])

    def test_one_method_and_invalid_inputs(self):
        self.assertEqual(blend(None, 110)[0], [0, 1, 0])
        self.assertEqual(blend(-20, 110, 100)[0], [0, .6, .4])
        self.assertEqual(blend(0, None, 100)[0], [0, 0, 1])
        self.assertIsNone(blend()[1]["blended_fair_value"])
        flagged = model.compute_blended_fair_value(company(110, 100), 105, True)
        self.assertEqual([p["weight"] for p in flagged["components"]], [0, .6, .4])
        self.assertTrue(flagged["is_cashflow_outlier"])

    def test_split_limit_is_exclusive(self):
        # Two methods get a stricter limit, because no third one can show which is off.
        for dcf, high, split in ((None, 175, False), (None, 175.1, True), (150, 250, False), (150, 250.1, True)):
            with self.subTest(dcf=dcf, high=high):
                self.assertEqual(bool(blend(dcf, high, 100, 180)[1]["split_note"]), split)
        for price in (100, 135, 250):  # Would otherwise be BUY, HOLD and SELL.
            view, _ = stance(None, 180, 100, price)
            self.assertEqual((view["stance"], view["conviction_label"]), ("HOLD", "Low conviction"))

    def test_split_blocks_calls_in_both_directions(self):
        for price in (60, 100, 150, 250, 400):
            with self.subTest(price=price):
                view, text = stance(100, 300, 180, price)
                self.assertEqual((view["stance"], view["conviction_label"]), ("HOLD", "Low conviction"))
                self.assertIn(" a HOLD for now", text)
        self.assertIn("estimates are widely split", stance(100, 300, 180, 150)[0]["stance_label"])

    def test_split_hold_is_shown_without_a_buy_or_sell_color(self):
        import re
        from unittest.mock import patch
        import main as ui

        def shown(*estimates, price):
            """The upside color and the text of the verdict card and the quote bar."""
            data = prepared(*estimates, price=price)
            with patch.object(ui, "st") as display:
                ui.quote_bar(data, slot=display)
            bar, card = display.html.call_args.args[0], ui.verdict_card(data)
            colors = [re.search(pattern, html)[1] for pattern, html in (
                (r'side</small><strong style="--tone:([^"]+)"', card), (r'<b style="--tone:([^"]+)"', bar))]
            return colors, [re.sub("<[^>]+>", "", html) for html in (card, bar)]

        for price in (100, 400):  # Large upside, then large downside.
            colors, texts = shown(100, 300, 180, price=price)
            self.assertEqual(colors, [ui.THEME["muted"]] * 2)
            for text in texts:
                self.assertIn("HOLD · Low conviction", text)
        for estimates, tone in (((130, 125, 120), "emerald"), ((75, 70, 72), "rose")):
            colors, texts = shown(*estimates, price=100)
            self.assertEqual(colors, [ui.THEME[tone]] * 2)
            self.assertNotIn("conviction", texts[1])

    def test_split_hold_is_neutral_in_the_valuation_card_popover_and_pdf(self):
        import re
        from io import BytesIO
        from unittest.mock import patch
        from pypdf import PdfReader
        import main as ui

        for estimates, price, tone in (((100, 300, 180), 100, "muted"), ((100, 300, 180), 400, "muted"),
                                       ((130, 125, 120), 100, "emerald"), ((75, 70, 72), 100, "rose")):
            with self.subTest(estimates=estimates, price=price):
                data = prepared(*estimates, price=price)
                valuation, split = data["headline"], analyzer.thesis_stance(data)["split"]
                self.assertEqual(split, tone == "muted")
                with patch.object(ui, "st") as display:
                    ui.comparison_card(valuation, "USD", split=split)
                    ui.valuation_popovers(valuation, "USD", split=split)
                html = " ".join(call.args[0] for call in display.html.call_args_list)
                self.assertIn(f'<b style="color:{ui.THEME[tone]}">', html)
                self.assertIn(f'<strong style="color:{ui.THEME[tone]}">', html)
                page = PdfReader(BytesIO(analyzer.research_pdf(data))).pages[0].get_contents().get_data().decode("latin-1")
                for shown in (analyzer.signed_percent(valuation["upside"]), analyzer.classify_valuation(valuation["upside"])["label"]):
                    fill = re.findall(r"([\d.]+) ([\d.]+) ([\d.]+) rg", page[:page.index(f"({shown})")])[-1]
                    self.assertEqual("#" + "".join(f"{round(255 * float(part)):02X}" for part in fill), ui.THEME[tone])

    def test_far_apart_estimates_show_their_range(self):
        import main as ui

        def text(*estimates):
            return ui.agreement_text(blend(*estimates)[1], lambda value: f"${value:,.2f}")

        self.assertEqual(text(100, 300, 180), "Models range from $100.00 to $300.00")
        self.assertEqual(text(None, 180, 100), "Models range from $100.00 to $180.00")
        # A flagged DCF has no weight, so it is not part of the range.
        flagged = model.compute_blended_fair_value(company(200, 100), 900, True)
        self.assertEqual(ui.agreement_text(flagged, str), "Models range from 100.0 to 200.0")
        self.assertEqual(text(100, 104, 98), "Estimates are close")
        self.assertEqual(text(None, 110), "Only one estimate available")

    def test_heavy_capex_still_explains_a_low_dcf(self):
        heavy = dict(ttm_statement=dict(cfo=100, capex=-69))
        self.assertEqual(blend(45, 105, 100, **heavy)[0], [.4, .4, .2])
        self.assertEqual(blend(300, 105, 100, 150, **heavy)[0][0], .05)

    def test_rule_holds_for_any_estimates(self):
        base = dict(DCF=2, Comps=2, Consensus=1)
        values = (5, 30, 60, 100, 104, 170, 240, 900)
        for size in (2, 3):
            for names in (("DCF", "Comps", "Consensus"),) if size == 3 else (("DCF", "Comps"), ("DCF", "Consensus"), ("Comps", "Consensus")):
                for estimates in product(values, repeat=size):
                    pool = dict(zip(names, estimates))
                    units = {n: base[n] for n in names}
                    weights, notes = model.damp_weights(pool, units)
                    self.assertEqual(sum(weights.values()), 1, pool)
                    self.assertTrue(all(0 < w <= model.WEIGHT_LIMIT for w in weights.values()), (pool, weights))
                    reduced = {name for name, *_ in notes}
                    self.assertTrue(all(weights[n] < base[n] / 5 for n in reduced), (pool, weights))
                    self.assertNotIn(sorted(pool, key=pool.get)[1] if size == 3 else None, reduced)
                    if len(reduced) > 1:
                        self.assertGreater(max(estimates), model.SPLIT_LIMIT * min(estimates))
                    # Neither the scale nor the order of the methods changes the outcome.
                    self.assertEqual(model.damp_weights({n: v * 4 for n, v in pool.items()}, units)[0], weights)
                    self.assertEqual(model.damp_weights(dict(reversed(pool.items())), units)[0], weights)

    def test_share_price_never_moves_the_weights(self):
        for estimates in ((80.55, 461.09, 231.90), (100, 300, 110), (150, 160, 60), (489, 968, 420)):
            found = set()
            for price in (150, 250, 450):
                weights, result = blend(*estimates, price)
                if not result["is_cashflow_outlier"]:  # The older price-gap check may still drop the DCF.
                    found.add(tuple(weights))
            with self.subTest(estimates=estimates):
                self.assertEqual(len(found), 1, found)


if __name__ == "__main__":
    unittest.main()
