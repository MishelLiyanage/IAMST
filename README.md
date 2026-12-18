# Memory-evolving generative agents for household cooking-fuel switching

Implementation of the model and evaluation protocol in *Memory-Evolving Generative Agents for Modelling Household
Energy-Source Switching under Price and Policy Shocks* (IAMST 2027).

## Setup

Python 3.11+ and [Ollama](https://ollama.com).

```powershell
pip install -r requirements.txt
ollama pull qwen2.5:3b-instruct
```

If Ollama is not on its default port, set `$env:FUELABM_OLLAMA_URL = "http://127.0.0.1:<port>"`.

## Run

| What | Command | Needs LLM |
|---|---|---|
| Tests | `python -m unittest discover -s tests -v` | no |
| RQ2: all policy scenarios, 300 households x 5 seeds (~1 min) | `python run.py policies` | no |
| RQ1: pilot comparison, 40 households x 3 seeds (hours on CPU) | `python run.py compare --config config/pilot.yaml` | yes |
| RQ1: full scale from the paper | `python run.py compare` | yes (slow) |
| Ablations | `python run.py compare --config config/pilot.yaml --models memory_only reflection_only short_window` | yes |
| RQ3: prompt variants and masking | `python run.py robustness --config config/pilot.yaml --seeds 1 --households 20` | yes |
| RQ3: a different model | add `--llm-model llama3.2:3b` (copy `results/` first; file names do not include the model) | yes |
| RQ2 with LLM agents | `python run.py policies --config config/pilot.yaml --policy-model dynamic` | yes |
| Rebuild tables and figures | `python run.py report` | no |

LLM responses are cached in `cache/llm.sqlite`, so an interrupted run can be restarted with the same command and
will replay completed calls quickly. Delete the cache to force fresh calls.

## Where things are

| Paper section | Code |
|---|---|
| 3.2 Population synthesis (IPF) | `fuelabm/population.py` |
| 3.4 Deterministic core, Eq. 1-3, 5, 6 | `fuelabm/core.py` |
| 3.5 LLM agents, memory, reflection | `fuelabm/agents.py`, `fuelabm/llm.py` |
| 3.6 Statistical model, baselines, ablations | `fuelabm/agents.py` |
| 3.7 Policy scenarios S0-S4 | `config/default.yaml` (`policies`) |
| 4.2 Metrics, Eq. 4 | `fuelabm/metrics.py`, `fuelabm/report.py` |
| 4.5 ODD description | `docs/ODD.md` |
| All parameters | `config/default.yaml` |

Outputs: `results/report/results.md` (tables, figure), `results/runs/` (household-week data), `results/logs/`
(every prompt and response).

## Status of the inputs - read before quoting results

| Input | Status |
|---|---|
| LPG price steps, Oct 2021-Dec 2022 | From press reports (links in `data/prices.csv`); Sep 2022 level inferred, some dates approximate |
| Kerosene price steps | From press reports; Nov 2022 date approximate |
| Electricity and firewood prices | **Assumed levels** |
| Weekly availability of each fuel | **Assumed**, shaped to follow press reports of the shortage |
| Baseline fuel shares, population marginals, budgets, appliance ownership | **Assumed**, loosely anchored to reported HIES 2019 income gradient |
| Emission factors | IPCC 2006 defaults for LPG, kerosene, wood; grid factor assumed |
| Observed 2022 fuel shares (validation target) | **Not available**; add `data/observed_shares.csv` to enable fuel-share RMSE |

Consequences:
- Outputs are a working pilot of the method. They are not empirical estimates for Sri Lanka.
- Because the shortage timeline is an assumed *input*, the fact that switching peaks mid-year is **not** evidence
  that a model reproduces the crisis. The pattern checks test behaviour conditional on that input.
- The statistical model is fitted to synthetic baseline choices, so its price response is weakly identified.

## Deviations and implementation choices not fixed by the paper
- One primary fuel per household-week.
- If no fuel is feasible the week is recorded as `none` (cooking need unmet).
- Memory retrieval is recency plus "weeks in which a fuel was blocked"; there is no embedding search.
- The solar decision is a hazard rule shared by all behavioural models, not an LLM call.
- The calibration period is used to fit the statistical model and set theta. LLM agents are run without tuning.
