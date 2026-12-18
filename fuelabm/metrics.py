"""Evaluation metrics (paper Table 4) and hypothesis diagnostics (Section 4.3)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .core import CLEAN, FUELS

DIRTY = ["firewood", "kerosene"]


def weekly_shares(df):
    s = df.groupby("week")["fuel"].value_counts(normalize=True).unstack(fill_value=0)
    return s.reindex(columns=FUELS + ["none"], fill_value=0)


def access_gap(df):
    """Equation (4): clean-fuel share in quintile 5 minus quintile 1, per week."""
    a = df.assign(clean=df.fuel.isin(CLEAN)).groupby(["week", "quintile"])["clean"].mean().unstack()
    return a[5] - a[1]


def fuel_share_rmse(df, observed):
    """observed: columns date + one column per fuel (shares). Simulation is aggregated to its resolution."""
    obs = observed.assign(date=pd.to_datetime(observed["date"])).sort_values("date")
    d = df.assign(date=pd.to_datetime(df["date"]))
    idx = np.searchsorted(obs["date"].values, d["date"].values, side="right") - 1
    d = d[idx >= 0].assign(bin=idx[idx >= 0])
    sim = d.groupby("bin")["fuel"].value_counts(normalize=True).unstack(fill_value=0)
    cols = [f for f in FUELS if f in obs.columns]
    sim = sim.reindex(columns=cols, fill_value=0)
    target = obs.iloc[sim.index][cols].to_numpy()
    return float(np.sqrt(((sim.to_numpy() - target) ** 2).mean()))


def onset_and_peak(share, rise=0.05):
    """Onset: first week the share is `rise` above week 0. Peak: week of the maximum."""
    above = np.flatnonzero(share.to_numpy() >= share.iloc[0] + rise)
    return (int(above[0]) if len(above) else None), int(share.to_numpy().argmax())


def switching_rate(df, by):
    d = df.assign(away=~df.fuel.eq(df.baseline_fuel))
    return d.groupby(by)["away"].mean()


def switch_timing_sd(df):
    """H2: within-quintile standard deviation of the first week an LPG household leaves LPG."""
    d = df[df.baseline_fuel.eq("lpg") & df.fuel.ne("lpg")]
    first = d.groupby(["quintile", "household"])["week"].min()
    sd = first.groupby("quintile").std()
    return float(sd.mean()) if sd.notna().any() else np.nan


def voluntary_lpg_avoidance(df):
    """H2: share of weeks in which LPG was feasible but not chosen, among LPG households,
    split by whether the household had already experienced >= 3 weeks without it."""
    d = df[df.baseline_fuel.eq("lpg")].sort_values(["household", "week"]).copy()
    miss = (~d.lpg_feasible).astype(int)
    d["past"] = miss.groupby(d.household).cumsum() - miss
    f = d[d.lpg_feasible & d.agent_decided]
    lo, hi = f[f.past < 3], f[f.past >= 3]
    rate = lambda x: float(x.fuel.ne("lpg").mean()) if len(x) else np.nan
    return rate(lo), rate(hi)


def summarise_run(df):
    sh = weekly_shares(df)
    onset, peak = onset_and_peak(sh[DIRTY].sum(axis=1))
    lo, hi = voluntary_lpg_avoidance(df)
    gap = access_gap(df) if {1, 5} <= set(df.quintile) else pd.Series([np.nan])
    return {
        "clean share (%)": 100 * df.fuel.isin(CLEAN).mean(),
        "firewood share (%)": 100 * df.fuel.eq("firewood").mean(),
        "kerosene share (%)": 100 * df.fuel.eq("kerosene").mean(),
        "unmet (%)": 100 * df.fuel.eq("none").mean(),
        "onset week": np.nan if onset is None else onset + 1,
        "peak week": peak + 1,
        "spending (Rs/wk)": df.spending.mean(),
        "CO2 incl. biogenic (kg/wk)": df.co2.mean(),
        "CO2 excl. biogenic (kg/wk)": df.co2_nonbiogenic.mean(),
        "energy-poor (%)": 100 * df.energy_poor.mean(),
        "forced fallback (%)": 100 * df.forced.mean(),
        "access gap (pp)": 100 * gap.mean(),
        "switch-timing SD (wk)": switch_timing_sd(df),
        "LPG avoided, <3 past shortages (%)": 100 * lo,
        "LPG avoided, >=3 past shortages (%)": 100 * hi,
    }


def pattern_checks(df):
    """Qualitative validation against press-documented patterns (fallback in Section 4.2)."""
    d = df.assign(month=pd.to_datetime(df.date).dt.month)
    q = lambda frame, months, fuels: frame[frame.month.isin(months)].fuel.isin(fuels).mean()
    rural = d[d.sector.eq("rural")]
    urban = d[d.sector.eq("urban")]
    out = {
        "LPG use falls in Apr-Jul vs Oct-Dec": q(d, [4, 5, 6, 7], ["lpg"]) < q(d, [10, 11, 12], ["lpg"]),
        "Firewood use rises in Apr-Jul vs Oct-Dec": q(d, [4, 5, 6, 7], ["firewood"]) > q(d, [10, 11, 12], ["firewood"]),
        "Rural firewood use above urban in Apr-Jul": q(rural, [4, 5, 6, 7], ["firewood"]) > q(urban, [4, 5, 6, 7], ["firewood"]),
        "LPG use recovers after supply returns": q(d, [10, 11, 12], ["lpg"]) > q(d, [5, 6], ["lpg"]),
    }
    return {k: bool(v) for k, v in out.items()}


def spearman_groups(df, documented):
    """Rank agreement of switching rates across groups with a documented ranking {group: rank}."""
    rate = switching_rate(df, "sector")
    groups = [g for g in documented if g in rate.index]
    return float(spearmanr([rate[g] for g in groups], [documented[g] for g in groups]).statistic)
