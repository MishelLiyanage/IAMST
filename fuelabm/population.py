"""Synthetic household population (paper Section 3.2, Table 2)."""
from dataclasses import dataclass

import numpy as np

SECTORS = ["urban", "rural", "estate"]


@dataclass
class Household:
    id: int
    sector: str
    quintile: int
    size: int
    budget: float            # weekly expenditure budget Y (Rs)
    apartment: bool
    baseline_fuel: str       # pre-crisis primary cooking fuel
    appliances: frozenset    # fuels the household can cook with
    collects_firewood: bool
    buffer: float            # assumed: ability to absorb a price rise
    risk: float              # assumed: risk tolerance in [0, 1]
    carbon: float            # assumed: carbon awareness in [0, 1]
    solar: bool = False


def ipf(seed, rows, cols, tol=1e-10, max_iter=1000):
    """Iterative proportional fitting of a 2-D table to row and column marginals."""
    t = np.array(seed, dtype=float)
    rows, cols = np.asarray(rows, float), np.asarray(cols, float)
    for _ in range(max_iter):
        t *= (rows / t.sum(1))[:, None]
        t *= cols / t.sum(0)
        if np.abs(t.sum(1) - rows).max() < tol:
            break
    return t


def _allocate(probs, n):
    """Integer cell counts summing to n (largest remainder), so marginals match closely."""
    raw = probs.ravel() * n
    counts = np.floor(raw).astype(int)
    order = np.argsort(-(raw - counts))
    counts[order[: n - counts.sum()]] += 1
    return counts.reshape(probs.shape)


def synthesise(cfg, n, seed):
    p = cfg["population"]
    rng = np.random.default_rng(seed)
    sector_share = np.array([p["sector_share"][s] for s in SECTORS])
    seed_table = np.array([p["quintile_given_sector"][s] for s in SECTORS]) * sector_share[:, None]
    table = ipf(seed_table, sector_share, np.full(5, 0.2))
    counts = _allocate(table / table.sum(), n)

    out = []
    for si, sector in enumerate(SECTORS):
        for qi in range(5):
            for _ in range(counts[si, qi]):
                apartment = rng.random() < p["apartment_share"][sector]
                p_lpg = min(0.97, p["p_lpg_by_quintile"][qi] * p["lpg_sector_factor"][sector])
                if apartment or rng.random() < p_lpg:
                    fuel = "electricity" if rng.random() < p["p_electric_given_clean"] else "lpg"
                elif rng.random() < p["p_kerosene_given_not_clean"][sector]:
                    fuel = "kerosene"
                else:
                    fuel = "firewood"
                app = {fuel}
                if not apartment:
                    app.add("firewood")
                    if rng.random() < p["p_owns_kerosene_stove"][sector]:
                        app.add("kerosene")
                if rng.random() < p["p_owns_electric_cooker"][qi]:
                    app.add("electricity")
                med = p["weekly_budget_median"][qi]
                out.append(Household(
                    id=len(out), sector=sector, quintile=qi + 1,
                    size=int(rng.choice(p["household_size"]["values"], p=p["household_size"]["probs"])),
                    budget=float(med * rng.lognormal(0, p["weekly_budget_sigma"])),
                    apartment=bool(apartment), baseline_fuel=fuel, appliances=frozenset(app),
                    collects_firewood=bool(not apartment and rng.random() < p["p_collects_firewood"][sector]),
                    buffer=float(rng.uniform(*p["budget_buffer_range"])),
                    risk=float(rng.beta(2, 2)), carbon=float(rng.beta(2, 3)),
                ))
    return out
