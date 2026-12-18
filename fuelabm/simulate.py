"""Weekly simulation loop for one (model, policy, seed) run."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .agents import AGENTS, LLM_AGENTS, StatisticalAgent, fit_mnl
from .config import ROOT
from .core import Environment, account, drift_risk, options_for
from .llm import LLM
from .population import synthesise


def burden_threshold(cfg, households, seed):
    """theta: configured value, else the 90th percentile of pre-crisis burden on baseline fuels."""
    if cfg["core"]["burden_threshold"] is not None:
        return cfg["core"]["burden_threshold"]
    env = Environment(cfg, "calibration", seed, len(households))
    b = [account(cfg, env, hh, hh.baseline_fuel, 0)["burden"] for hh in households]
    return float(np.quantile(b, 0.90))


def solar_decisions(cfg, households, policy, seed, t):
    """Secondary decision: rooftop solar. A deterministic hazard rule shared by all behavioural models."""
    s = cfg["solar"]
    if t % s["decision_every_weeks"]:
        return
    subsidy = policy.get("solar_subsidy", s["base_subsidy"])
    for hh in households:
        if hh.solar or hh.apartment or hh.quintile not in s["eligible_quintiles"]:
            continue
        u = np.random.default_rng([seed, 31337, hh.id, t]).random()
        p = s["base_weekly_hazard"] * np.exp(s["subsidy_elasticity"] * (subsidy - s["base_subsidy"])) \
            * (0.5 + hh.risk) * (0.5 + hh.carbon)
        hh.solar = bool(u < p)


def run(cfg, model, policy_name="S0", seed=1, period="test", out_dir=None, tag=None):
    name = tag or f"{model}__{policy_name}__seed{seed}__{period}"
    out_dir = out_dir or ROOT / "results" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)

    policy = cfg["policies"][policy_name]
    households = synthesise(cfg, cfg["households"], seed)
    theta = burden_threshold(cfg, households, seed)
    env = Environment(cfg, period, seed, len(households), policy)

    llm = LLM(cfg, ROOT / "results" / "logs" / f"{name}.jsonl") if model in LLM_AGENTS else None
    if model == "statistical":
        cal = Environment(cfg, "calibration", seed, len(households))
        agent = StatisticalAgent(cfg, households, seed, beta=fit_mnl(cfg, cal, households))
    else:
        agent = AGENTS[model](cfg, households, seed, llm)

    pool = ThreadPoolExecutor(cfg["llm"]["workers"] if llm else 1)
    rows, started = [], time.time()
    previous = {hh.id: hh.baseline_fuel for hh in households}
    for t in range(env.T):
        solar_decisions(cfg, households, policy, seed, t)
        opts = {hh.id: options_for(cfg, env, hh, t) for hh in households}

        def decide(hh):
            feasible, blocked = opts[hh.id]
            if not feasible:
                return None, False
            if len(feasible) == 1:                 # rule selects it, no LLM call
                return next(iter(feasible)), False
            return agent.choose(hh, t, feasible, blocked), True

        choices = list(pool.map(decide, households))
        for hh, (fuel, decided) in zip(households, choices):
            feasible, blocked = opts[hh.id]
            acc = account(cfg, env, hh, fuel, t)
            clean_feasible = any(f in ("lpg", "electricity") for f in feasible)
            forced = fuel in (None, "firewood", "kerosene") and not clean_feasible
            rows.append(dict(
                model=model, policy=policy_name, seed=seed, period=period, week=t,
                date=env.dates[t].date().isoformat(), household=hh.id, sector=hh.sector,
                quintile=hh.quintile, apartment=hh.apartment, baseline_fuel=hh.baseline_fuel,
                fuel=fuel or "none", n_feasible=len(feasible), agent_decided=decided,
                lpg_owned="lpg" in hh.appliances, lpg_feasible="lpg" in feasible,
                solar=hh.solar, risk=round(hh.risk, 4), **acc,
                forced=forced, energy_poor=bool(acc["burden"] > theta or forced),
            ))
            agent.observe(hh, t, fuel, acc["spending"], blocked)
            if cfg["core"]["drift"]["enabled"]:
                s = -1 if previous[hh.id] in blocked else 0 if fuel == previous[hh.id] else 1
                hh.risk = drift_risk(hh.risk, cfg["core"]["drift"]["delta"], s)
            previous[hh.id] = fuel
        list(pool.map(lambda hh: agent.reflect(hh, t), households))
        if llm:
            el = time.time() - started
            print(f"[{name}] week {t + 1:2d}/{env.T}  calls={llm.calls}  cached={llm.cached}  "
                  f"invalid={llm.invalid}  {el / 60:6.1f} min", flush=True)
    pool.shutdown()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    meta = dict(model=model, policy=policy_name, seed=seed, period=period, theta=theta,
                seconds=round(time.time() - started, 1), config=cfg,
                llm_calls=llm.calls if llm else 0, llm_cached=llm.cached if llm else 0,
                llm_invalid=llm.invalid if llm else 0, fallbacks=getattr(agent, "fallbacks", 0))
    (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if llm:
        llm.close()
    print(f"[{name}] done in {meta['seconds'] / 60:.1f} min")
    return df, meta
