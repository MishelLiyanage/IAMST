"""Deterministic simulation core: prices, supply, feasibility, accounting (paper Section 3.4)."""
from datetime import timedelta

import numpy as np
import pandas as pd

from .config import ROOT

FUELS = ["lpg", "firewood", "kerosene", "electricity"]
CLEAN = {"lpg", "electricity"}
SUPPLY_COLUMNS = {
    "lpg": "p_lpg_unavailable",
    "kerosene": "p_kerosene_unavailable",
    "electricity": "p_electric_cooking_disrupted",
}


class Environment:
    """Weekly prices and availability for one period, policy and seed.

    Availability draws depend only on (seed, household, week, fuel), so every behavioural
    model and every policy faces the same shock sequence (common random numbers).
    """

    def __init__(self, cfg, period, seed, n_households, policy=None):
        self.cfg, self.policy = cfg, policy or {}
        spec = cfg["periods"][period]
        self.dates = [pd.Timestamp(spec["start"]) + timedelta(weeks=t) for t in range(spec["weeks"])]
        self.T = len(self.dates)

        prices = pd.read_csv(ROOT / "data" / "prices.csv", parse_dates=["date"]).set_index("date")
        # a price applies from the first week in which it is in force at week's end
        self.prices = prices.reindex([d + timedelta(days=6) for d in self.dates], method="ffill")

        avail = pd.read_csv(ROOT / "data" / "availability.csv").set_index("month")
        months = [d.strftime("%Y-%m") if d.year >= 2022 else "2021-01" for d in self.dates]
        rng = np.random.default_rng([seed, 7919])
        u = rng.random((n_households, self.T, len(SUPPLY_COLUMNS)))
        self.available = {"firewood": np.ones((n_households, self.T), bool)}
        for j, (fuel, col) in enumerate(SUPPLY_COLUMNS.items()):
            p = avail.loc[months, col].to_numpy()
            if self.policy.get("supply_limits") is False:
                p = np.full(self.T, avail.loc["2021-01", col])
            self.available[fuel] = u[:, :, j] >= p[None, :]

    def price_per_mj(self, hh, fuel, t):
        f = self.cfg["fuels"][fuel]
        price = float(self.prices[f["price_column"]].iloc[t]) / f["mj_per_unit"]
        pol = self.policy
        if fuel == "lpg":
            if t >= pol.get("shock_start_week", 0):
                price *= pol.get("lpg_price_multiplier", 1.0)
        if fuel in ("lpg", "kerosene"):
            price *= 1 + pol.get("fossil_levy", 0.0)
        if fuel == "lpg" and hh.quintile in pol.get("lpg_discount_quintiles", []):
            price *= 1 - pol.get("lpg_discount", 0.0)
        if fuel == "firewood" and hh.collects_firewood:
            price *= self.cfg["core"]["collected_firewood_price_factor"]
        if fuel == "electricity" and hh.solar:
            price *= self.cfg["solar"]["electricity_price_factor"]
        return price


def quantity_mj(cfg, hh, fuel):
    """u_ift: delivered energy needed to cook for one week with this fuel."""
    c = cfg["core"]
    return (c["useful_mj_base"] + c["useful_mj_per_person"] * hh.size) / cfg["fuels"][fuel]["efficiency"]


def options_for(cfg, env, hh, t):
    """Return (feasible {fuel: weekly cost}, blocked {fuel: reason}); the keys of the first are F_it."""
    feasible, blocked = {}, {}
    cap = cfg["core"]["max_cooking_share"] * hh.budget * (1 + hh.buffer)
    for fuel in FUELS:
        if fuel not in hh.appliances:
            continue
        cost = env.price_per_mj(hh, fuel, t) * quantity_mj(cfg, hh, fuel)
        if not env.available[fuel][hh.id, t]:
            blocked[fuel] = "no supply"
        elif cost > cap:
            blocked[fuel] = "unaffordable"
        else:
            feasible[fuel] = cost
    return feasible, blocked


def account(cfg, env, hh, fuel, t):
    """Equations (1)-(3) for the fuel actually used; fuel=None means cooking need unmet."""
    if fuel is None:
        return dict(spending=0.0, co2=0.0, co2_nonbiogenic=0.0, burden=0.0)
    u = quantity_mj(cfg, hh, fuel)
    spending = env.price_per_mj(hh, fuel, t) * u
    f = cfg["fuels"][fuel]
    co2 = f["kgco2_per_mj"] * u
    if fuel == "electricity" and hh.solar:
        co2 *= cfg["solar"]["electricity_price_factor"]
    return dict(spending=spending, co2=co2,
                co2_nonbiogenic=0.0 if f["biogenic"] else co2, burden=spending / hh.budget)


def drift_risk(risk, delta, s):
    """Equation (5)."""
    return min(1.0, max(0.0, risk + delta * s))


def llm_call_count(H, T, c, k, r):
    """Equation (6)."""
    return H * T * c + H * (T // k) * r
