"""Run with: python -m unittest discover -s tests -v   (no LLM needed)"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fuelabm import agents as A  # noqa: E402
from fuelabm import core as C  # noqa: E402
from fuelabm import metrics as M  # noqa: E402
from fuelabm import simulate as S  # noqa: E402
from fuelabm.config import load_config  # noqa: E402
from fuelabm.population import Household, ipf, synthesise  # noqa: E402


def household(**kw):
    base = dict(id=0, sector="rural", quintile=1, size=4, budget=10000.0, apartment=False,
                baseline_fuel="lpg", appliances=frozenset(C.FUELS), collects_firewood=False,
                buffer=0.0, risk=0.5, carbon=0.5)
    return Household(**{**base, **kw})


class Core(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.env = C.Environment(self.cfg, "calibration", 1, 1)
        for f in self.env.available:
            self.env.available[f][:] = True

    def test_eq1_to_eq3(self):
        hh = household()
        a = C.account(self.cfg, self.env, hh, "lpg", 0)
        u = (20 + 7.5 * 4) / 0.55
        self.assertAlmostEqual(a["spending"], 1493 / 576 * u)
        self.assertAlmostEqual(a["co2"], 0.0631 * u)
        self.assertAlmostEqual(a["burden"], a["spending"] / 10000)

    def test_firewood_is_biogenic(self):
        a = C.account(self.cfg, self.env, household(), "firewood", 0)
        self.assertGreater(a["co2"], 0)
        self.assertEqual(a["co2_nonbiogenic"], 0)

    def test_feasibility_needs_appliance(self):
        f, _ = C.options_for(self.cfg, self.env, household(appliances=frozenset({"lpg"})), 0)
        self.assertEqual(set(f), {"lpg"})

    def test_feasibility_needs_supply(self):
        self.env.available["lpg"][0, 0] = False
        f, b = C.options_for(self.cfg, self.env, household(), 0)
        self.assertNotIn("lpg", f)
        self.assertEqual(b["lpg"], "no supply")

    def test_feasibility_needs_budget(self):
        f, b = C.options_for(self.cfg, self.env, household(budget=100.0), 0)
        self.assertEqual(f, {})
        self.assertTrue(all(r == "unaffordable" for r in b.values()))

    def test_eq5_is_clipped(self):
        self.assertEqual(C.drift_risk(0.99, 0.05, 1), 1.0)
        self.assertEqual(C.drift_risk(0.01, 0.05, -1), 0.0)

    def test_eq6_matches_paper_illustration(self):
        self.assertEqual(C.llm_call_count(300, 52, 1, 4, 1), 19500)
        self.assertEqual(C.llm_call_count(300, 52, 1, 4, 0), 15600)

    def test_price_timeline(self):
        env = C.Environment(self.cfg, "test", 1, 1)
        col = env.prices["lpg_rs_per_12_5kg"]
        self.assertEqual(col.iloc[0], 2675)
        self.assertEqual(col.iloc[20], 4860)

    def test_same_shocks_across_policies(self):
        a = C.Environment(self.cfg, "test", 3, 20, self.cfg["policies"]["S0"])
        b = C.Environment(self.cfg, "test", 3, 20, self.cfg["policies"]["S1"])
        for f in C.FUELS:
            np.testing.assert_array_equal(a.available[f], b.available[f])

    def test_policy_prices(self):
        p, hh = self.cfg["policies"], household()
        base = C.Environment(self.cfg, "test", 1, 1).price_per_mj(hh, "lpg", 10)
        s1 = C.Environment(self.cfg, "test", 1, 1, p["S1"]).price_per_mj(hh, "lpg", 10)
        rich = C.Environment(self.cfg, "test", 1, 1, p["S1"]).price_per_mj(household(quintile=5), "lpg", 10)
        s4 = C.Environment(self.cfg, "test", 1, 1, p["S4"]).price_per_mj(hh, "lpg", 10)
        self.assertAlmostEqual(s1, base * 0.7)
        self.assertAlmostEqual(rich, base)
        self.assertAlmostEqual(s4, base * 1.2)


class Population(unittest.TestCase):
    def test_ipf_matches_marginals(self):
        t = ipf(np.random.default_rng(0).random((3, 5)) + .1, [.2, .75, .05], [.2] * 5)
        np.testing.assert_allclose(t.sum(1), [.2, .75, .05], atol=1e-6)
        np.testing.assert_allclose(t.sum(0), [.2] * 5, atol=1e-6)

    def test_deterministic_given_seed(self):
        cfg = load_config()
        self.assertEqual(synthesise(cfg, 100, 5), synthesise(cfg, 100, 5))

    def test_size_and_sector_totals(self):
        hh = synthesise(load_config(), 300, 1)
        self.assertEqual(len(hh), 300)
        self.assertAlmostEqual(sum(h.sector == "rural" for h in hh) / 300, .77, delta=.03)


class Agents(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.hh = [household()]
        self.feasible = {"lpg": 700.0, "firewood": 500.0}
        self.blocked = {"kerosene": "no supply"}

    def agent(self, cls, reply=None, variant="base"):
        self.cfg["llm"]["prompt_variant"] = variant
        llm = mock.Mock()
        llm.ask.return_value = reply
        return cls(self.cfg, self.hh, 1, llm)

    def test_choice_schema_contains_only_feasible_fuels(self):
        a = self.agent(A.StaticLLMAgent, {"choice": "firewood", "reason": "x"})
        self.assertEqual(a.choose(self.hh[0], 0, self.feasible, self.blocked), "firewood")
        schema = a.llm.ask.call_args.args[1]
        self.assertEqual(set(schema["properties"]["choice"]["enum"]), {"LPG (bottled gas)", "firewood"})

    def test_invalid_output_uses_rule_default(self):
        a = self.agent(A.StaticLLMAgent, None)
        self.assertEqual(a.choose(self.hh[0], 0, self.feasible, self.blocked), "lpg")
        self.assertEqual(a.fallbacks, 1)

    def test_prompts_name_no_country_year_or_event(self):
        for v in ["base", "reordered", "reworded", "masked"]:
            text = self.agent(A.StaticLLMAgent, variant=v).prompt(self.hh[0], 0, self.feasible, self.blocked).lower()
            for word in ["sri lanka", "colombo", "2022", "crisis", "rupee", "litro"]:
                self.assertNotIn(word, text)

    def test_masked_prompt_hides_fuel_names(self):
        text = self.agent(A.StaticLLMAgent, variant="masked").prompt(self.hh[0], 0, self.feasible, self.blocked).lower()
        for word in ["lpg", "firewood", "kerosene", "electric"]:
            self.assertNotIn(word, text)

    def test_static_keeps_no_memory(self):
        a = self.agent(A.StaticLLMAgent)
        before = a.prompt(self.hh[0], 5, self.feasible, self.blocked)
        a.observe(self.hh[0], 0, "firewood", 500, self.blocked)
        self.assertEqual(before, a.prompt(self.hh[0], 5, self.feasible, self.blocked))

    def test_dynamic_memory_and_reflection(self):
        a = self.agent(A.DynamicLLMAgent, {"belief": "keep a backup fuel"})
        for t in range(4):
            a.observe(self.hh[0], t, "firewood", 500, self.blocked)
            a.reflect(self.hh[0], t)
        self.assertEqual(a.llm.ask.call_count, 1)           # only at week k = 4
        p = a.prompt(self.hh[0], 4, self.feasible, self.blocked)
        self.assertIn("keep a backup fuel", p)
        self.assertIn("What you remember", p)

    def test_ablations(self):
        m = self.agent(A.MemoryOnlyAgent, {"belief": "B"})
        r = self.agent(A.ReflectionOnlyAgent, {"belief": "B"})
        for a in (m, r):
            for t in range(4):
                a.observe(self.hh[0], t, "firewood", 500, {})
                a.reflect(self.hh[0], t)
        self.assertEqual(m.llm.ask.call_count, 0)
        self.assertNotIn("remember", r.context(self.hh[0], 4))
        s = self.agent(A.ShortWindowAgent)
        for t in range(12):
            s.observe(self.hh[0], t, "firewood", 500, self.blocked)
        self.assertNotIn("week 3:", s.context(self.hh[0], 12))


class Metrics(unittest.TestCase):
    def test_access_gap(self):
        df = pd.DataFrame(dict(week=[0] * 4, quintile=[1, 1, 5, 5], fuel=["firewood", "lpg", "lpg", "electricity"]))
        self.assertAlmostEqual(M.access_gap(df).iloc[0], 0.5)

    def test_rmse_zero_on_perfect_match(self):
        df = pd.DataFrame(dict(date=["2022-01-03"] * 2 + ["2022-02-07"] * 2, fuel=["lpg", "firewood", "firewood", "firewood"]))
        obs = pd.DataFrame(dict(date=["2022-01-01", "2022-02-01"], lpg=[.5, 0], firewood=[.5, 1]))
        self.assertAlmostEqual(M.fuel_share_rmse(df, obs), 0)


class EndToEnd(unittest.TestCase):
    def test_all_models_run_with_mock_llm(self):
        cfg = load_config(households=25, llm={"backend": "mock"}, periods={"test": {"weeks": 8}})
        with tempfile.TemporaryDirectory() as d, mock.patch.object(S, "ROOT", Path(d)):
            for name in A.AGENTS:
                df, _ = S.run(cfg, name, "S0", 1, out_dir=Path(d))
                self.assertEqual(len(df), 25 * 8)
                self.assertFalse(df.fuel.isna().any())


if __name__ == "__main__":
    unittest.main()
