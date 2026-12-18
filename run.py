"""Command-line entry point. See README.md."""
import argparse

from fuelabm.agents import AGENTS
from fuelabm.config import ROOT, load_config
from fuelabm.report import build
from fuelabm.simulate import run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["compare", "policies", "robustness", "report"])
    ap.add_argument("--config", help="YAML file merged over config/default.yaml")
    ap.add_argument("--models", nargs="+", choices=list(AGENTS), default=["cheapest", "statistical", "static", "dynamic"])
    ap.add_argument("--policy-model", default="statistical", choices=list(AGENTS))
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--households", type=int)
    ap.add_argument("--weeks", type=int, help="shorten the test period")
    ap.add_argument("--llm-model", help="any model tag served by Ollama")
    a = ap.parse_args()

    over = {"llm": {}}
    if a.households:
        over["households"] = a.households
    if a.seeds:
        over["seeds"] = a.seeds
    if a.weeks:
        over["periods"] = {"test": {"weeks": a.weeks}}
    if a.llm_model:
        over["llm"]["model"] = a.llm_model
    cfg = load_config(a.config, **over)

    if a.command == "compare":                      # RQ1
        for seed in cfg["seeds"]:
            for model in a.models:
                run(cfg, model, "S0", seed)
    elif a.command == "policies":                   # RQ2
        for seed in cfg["seeds"]:
            for policy in cfg["policies"]:
                run(cfg, a.policy_model, policy, seed, out_dir=ROOT / "results" / "policies")
    elif a.command == "robustness":                 # RQ3
        for seed in cfg["seeds"]:
            for variant in ["base", "reordered", "reworded", "masked"]:
                c = dict(cfg, llm={**cfg["llm"], "prompt_variant": variant})
                run(c, "static", "S0", seed, out_dir=ROOT / "results" / "robustness",
                    tag=f"static__{variant}__seed{seed}")
    build()


if __name__ == "__main__":
    main()
