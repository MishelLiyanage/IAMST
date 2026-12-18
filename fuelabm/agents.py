"""Behavioural models (paper Sections 3.5 and 3.6). Each one picks a fuel from the feasible set."""
import numpy as np
from scipy.optimize import minimize

from .core import FUELS, account, options_for

# ---------------------------------------------------------------- reference and statistical


class CheapestAgent:
    name = "cheapest"

    def __init__(self, cfg, households, seed, llm=None):
        pass

    def choose(self, hh, t, feasible, blocked):
        return min(feasible, key=feasible.get)

    def observe(self, hh, t, fuel, spending, blocked):
        pass

    def reflect(self, hh, t):
        pass


def _features(hh, fuel, cost):
    x = np.zeros(14)
    k = FUELS.index(fuel)
    if k != 1:                                        # firewood is the reference alternative
        j = [0, None, 1, 2][k]
        x[j] = 1                                      # alternative-specific constant
        x[3 + j] = (hh.quintile - 3) / 2              # x income
        x[6 + j] = float(hh.sector == "urban")        # x urban
        x[9 + j] = float(fuel == hh.baseline_fuel)    # x habitual fuel
    x[12] = 100 * cost / hh.budget                    # cost, % of weekly budget
    x[13] = float(fuel == "firewood" and hh.collects_firewood)
    return x


def fit_mnl(cfg, env, households, l2=0.05):
    """Conditional logit on calibration weeks; the observed choice is the baseline primary fuel."""
    X, mask, y = [], [], []
    for t in range(env.T):
        for hh in households:
            feasible, _ = options_for(cfg, env, hh, t)
            if hh.baseline_fuel not in feasible or len(feasible) < 2:
                continue
            X.append([_features(hh, f, feasible.get(f, 0.0)) for f in FUELS])
            mask.append([f in feasible for f in FUELS])
            y.append(FUELS.index(hh.baseline_fuel))
    X, mask, y = np.array(X), np.array(mask), np.array(y)
    rows = np.arange(len(y))

    def loss(b):
        v = np.where(mask, X @ b, -1e9)
        v -= v.max(1, keepdims=True)
        p = np.exp(v)
        p /= p.sum(1, keepdims=True)
        nll = -np.log(p[rows, y] + 1e-12).mean() + l2 * (b @ b) / len(b)
        grad = np.einsum("na,nak->k", p, X) / len(y) - X[rows, y].mean(0) + 2 * l2 * b / len(b)
        return nll, grad

    return minimize(loss, np.zeros(14), jac=True, method="L-BFGS-B").x


class StatisticalAgent:
    """Random-utility agent. Taste shocks are drawn once per household, so choices change only
    when prices or the feasible set change."""
    name = "statistical"

    def __init__(self, cfg, households, seed, llm=None, beta=None):
        self.beta = beta
        rng = np.random.default_rng([seed, 104729])
        self.taste = rng.gumbel(size=(len(households), len(FUELS)))

    def choose(self, hh, t, feasible, blocked):
        return max(feasible, key=lambda f: _features(hh, f, feasible[f]) @ self.beta
                   + self.taste[hh.id, FUELS.index(f)])

    def observe(self, hh, t, fuel, spending, blocked):
        pass

    def reflect(self, hh, t):
        pass


# ---------------------------------------------------------------- LLM agents

LABELS = {"lpg": "LPG (bottled gas)", "firewood": "firewood", "kerosene": "kerosene",
          "electricity": "electric cooker"}
MASKED = {"lpg": "Fuel K", "firewood": "Fuel M", "kerosene": "Fuel R", "electricity": "Fuel T"}
MASKED_DESC = {"lpg": "clean, fast, bought in large refills", "firewood": "smoky, slow, needs effort to handle",
               "kerosene": "some smell and soot, bought in small amounts", "electricity": "clean, depends on a network"}


def _level(x):
    return "low" if x < 1 / 3 else "moderate" if x < 2 / 3 else "high"


class StaticLLMAgent:
    """Condition B: fixed profile, no memory."""
    name = "static"

    def __init__(self, cfg, households, seed, llm):
        self.cfg, self.llm, self.seed = cfg, llm, seed
        self.variant = cfg["llm"]["prompt_variant"]
        self.fallbacks = 0

    def label(self, fuel):
        return (MASKED if self.variant == "masked" else LABELS)[fuel]

    def profile(self, hh):
        income = ["lowest", "lower-middle", "middle", "upper-middle", "highest"][hh.quintile - 1]
        home = "an apartment" if hh.apartment else "a house"
        owns = ", ".join(self.label(f) for f in FUELS if f in hh.appliances)
        s = (f"You decide how your household cooks. Household: {hh.sector} area, {home}, {hh.size} people, "
             f"{income} income fifth, weekly budget about {round(hh.budget, -2):.0f}. "
             f"You can cook with: {owns}. You have normally cooked with {self.label(hh.baseline_fuel)}. ")
        if hh.collects_firewood and self.variant != "masked":
            s += "You can collect some firewood yourselves. "
        s += f"Your tolerance for risk is {_level(hh.risk)} and your concern about emissions is {_level(hh.carbon)}."
        return s

    def context(self, hh, t):
        return ""

    def prompt(self, hh, t, feasible, blocked):
        order = list(feasible)
        if self.variant == "reordered":
            order = order[::-1]
        lines = []
        for f in order:
            desc = f" ({MASKED_DESC[f]})" if self.variant == "masked" else ""
            lines.append(f"- {self.label(f)}{desc}: costs {feasible[f]:.0f} this week")
        state = "Available and affordable this week:\n" + "\n".join(lines)
        if blocked:
            state += "\nNot an option this week: " + "; ".join(f"{self.label(f)} ({r})" for f, r in blocked.items())
        if self.variant == "reworded":
            ask = ("Which one will this household use as its main cooking fuel for the coming week? "
                   "Return JSON containing your choice and a justification of at most 12 words.")
        else:
            ask = ("Choose the main cooking fuel for this week, as this household realistically would. "
                   "Answer in JSON with your choice and a reason of at most 12 words.")
        ctx = self.context(hh, t)
        return "\n\n".join(x for x in [self.profile(hh), ctx, state, ask] if x)

    def choose(self, hh, t, feasible, blocked):
        labels = {self.label(f): f for f in feasible}
        enum = list(labels)[::-1] if self.variant == "reordered" else list(labels)
        schema = {"type": "object", "required": ["choice", "reason"], "properties": {
            "choice": {"type": "string", "enum": enum}, "reason": {"type": "string"}}}
        out = self.llm.ask(self.prompt(hh, t, feasible, blocked), schema,
                           seed=self.seed * 1_000_000 + hh.id * 1000 + t,
                           meta={"kind": "decision", "household": hh.id, "week": t})
        if out is None:                                # invalid twice: rule-based default
            self.fallbacks += 1
            return hh.baseline_fuel if hh.baseline_fuel in feasible else min(feasible, key=feasible.get)
        return labels[out["choice"]]

    def observe(self, hh, t, fuel, spending, blocked):
        pass

    def reflect(self, hh, t):
        pass


class DynamicLLMAgent(StaticLLMAgent):
    """Condition C: memory stream + periodic reflection. Ablations switch parts off."""
    name = "dynamic"
    use_reflection = True
    use_retrieval = True
    window = None

    def __init__(self, cfg, households, seed, llm):
        super().__init__(cfg, households, seed, llm)
        self.m = cfg["memory"]
        self.memory = {hh.id: [] for hh in households}
        self.belief = {hh.id: "" for hh in households}

    def _visible(self, hh, t):
        w = self.window or self.m["window"]
        return [x for x in self.memory[hh.id] if w is None or x[0] >= t - w]

    def context(self, hh, t):
        parts = []
        if self.use_reflection and self.belief[hh.id]:
            parts.append("What you have come to believe: " + self.belief[hh.id])
        if self.use_retrieval:
            mem = self._visible(hh, t)
            recent = mem[-self.m["recent"]:]
            older = [x for x in mem[: -self.m["recent"]] if x[2]][-self.m["relevant"]:]
            if recent or older:
                parts.append("What you remember:\n" + "\n".join(f"- week {x[0] + 1}: {x[1]}" for x in older + recent))
        return "\n".join(parts)

    def observe(self, hh, t, fuel, spending, blocked):
        text = (f"cooked with {self.label(fuel)}, spent {spending:.0f}." if fuel
                else "could not cook as usual; no fuel was both available and affordable.")
        if blocked:
            text += " " + "; ".join(f"{self.label(f)}: {r}" for f, r in blocked.items()) + "."
        self.memory[hh.id].append((t, text, bool(blocked)))

    def reflect(self, hh, t):
        if not self.use_reflection or (t + 1) % self.m["reflection_interval"]:
            return
        mem = self._visible(hh, t)[-2 * self.m["reflection_interval"]:]
        prev = f"Your earlier belief: {self.belief[hh.id]}\n" if self.belief[hh.id] else ""
        prompt = (self.profile(hh) + "\n\n" + prev + "Recent weeks:\n"
                  + "\n".join(f"- week {x[0] + 1}: {x[1]}" for x in mem)
                  + "\n\nIn one sentence of at most 30 words, state what this household now believes about "
                    "its cooking fuels and what it should do. Answer in JSON.")
        schema = {"type": "object", "required": ["belief"], "properties": {"belief": {"type": "string"}}}
        out = self.llm.ask(prompt, schema, seed=self.seed * 1_000_000 + hh.id * 1000 + t + 500,
                           meta={"kind": "reflection", "household": hh.id, "week": t})
        if out is not None:
            self.belief[hh.id] = out["belief"][:300]


class MemoryOnlyAgent(DynamicLLMAgent):
    name = "memory_only"
    use_reflection = False


class ReflectionOnlyAgent(DynamicLLMAgent):
    name = "reflection_only"
    use_retrieval = False


class ShortWindowAgent(DynamicLLMAgent):
    name = "short_window"
    window = 4


AGENTS = {a.name: a for a in [CheapestAgent, StatisticalAgent, StaticLLMAgent, DynamicLLMAgent,
                              MemoryOnlyAgent, ReflectionOnlyAgent, ShortWindowAgent]}
LLM_AGENTS = {"static", "dynamic", "memory_only", "reflection_only", "short_window"}
