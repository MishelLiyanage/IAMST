# ODD description

Model description following the structure of the ODD protocol (Grimm et al., 2020).

## 1. Purpose and patterns
To test whether LLM agents with memory and reflection reproduce household cooking-fuel switching under a
supply and price shock more closely than fixed-profile LLM agents or a statistical choice model, and to compare
policy measures under identical shocks. Patterns used for qualitative evaluation: LPG use falls during the
April-July shortage; firewood use rises; rural firewood use exceeds urban; LPG use recovers when supply returns.

## 2. Entities, state variables and scales
- **Household**: sector, income quintile, size, weekly budget, apartment flag, pre-crisis fuel, appliances,
  firewood-collection flag, budget buffer, risk tolerance, carbon awareness, solar ownership. Dynamic agents also
  hold a memory stream and a current reflection.
- **Environment**: weekly fuel prices, household-week availability of LPG, kerosene and electric cooking, policy settings.
- **Scales**: one step is one week. Calibration period: 39 weeks from 4 Jan 2021. Test period: 52 weeks from 3 Jan 2022.
  300 households in the full configuration. No explicit geography beyond sector.

## 3. Process overview and scheduling
Each week, in order:
1. Eligible households make the (quarterly) rooftop-solar decision.
2. The core builds each household's feasible fuel set from appliances, availability and affordability.
3. A primary fuel is chosen: none if the set is empty, the only option if it has one element, otherwise by the
   behavioural model. Households decide simultaneously and do not interact.
4. The core computes spending, emissions, energy burden and poverty flags.
5. The outcome is passed to the agent (memory), and optional risk drift is applied.
6. Every k weeks, dynamic agents reflect on recent memories.

## 4. Design concepts
- **Basic principles**: separation of world mechanics (deterministic) from agent choice; fuel stacking enters through
  appliance ownership.
- **Emergence**: aggregate fuel shares and the clean-fuel access gap.
- **Adaptation**: statistical agents respond to prices and the feasible set; static LLM agents to the current state
  and profile; dynamic LLM agents also to remembered experience.
- **Objectives**: implicit for LLM agents; random utility for the statistical agent; minimum cost for the reference rule.
- **Learning**: only in dynamic agents (memory and reflection).
- **Prediction**: none explicit.
- **Sensing**: own profile, feasible options and their costs, blocked options and why.
- **Interaction**: none between households.
- **Stochasticity**: population synthesis, availability draws, taste shocks, LLM sampling, solar adoption. All are seeded.
  Availability draws use common random numbers across models and policies.
- **Collectives**: none.
- **Observation**: one row per household-week (see `results/runs/*.csv`); prompts and responses in `results/logs/`.

## 5. Initialisation
Households are synthesised by iterative proportional fitting of sector x income-quintile cells to the marginals in
`config/default.yaml`; remaining attributes are drawn conditional on cell. Memories and beliefs start empty.

## 6. Input data
`data/prices.csv` (dated price steps, with per-row provenance) and `data/availability.csv` (monthly probabilities that
a fuel is unavailable to a household in a week; currently assumed).

## 7. Submodels
- **Feasibility**: fuel f is in F_it if the household owns the appliance, f is available to it in week t, and
  cost_ift <= max_cooking_share * Y_i * (1 + buffer_i).
- **Quantity**: u_ift = (useful_base + useful_per_person * size_i) / efficiency_f.
- **Accounting**: Equations (1)-(4) of the paper. With one primary fuel per week the sums in (1) and (2) have one term.
  Theta defaults to the 90th percentile of pre-crisis burden on baseline fuels.
- **Statistical agent**: conditional logit (alternative constants, income and urban interactions, habit, cost share,
  firewood collection), fitted on the calibration period; Gumbel taste shocks fixed per household.
- **LLM agents**: JSON-schema-constrained choice over feasible fuels; one retry, then the baseline fuel if feasible,
  else the cheapest feasible fuel. Memory retrieval returns the most recent memories plus the most recent older
  memories in which some fuel was blocked (recency + relevance filter; no embedding search).
- **Risk drift**: Equation (5), off by default. s = -1 if last week's fuel is blocked, 0 if the same fuel is kept, +1 otherwise.
- **Solar**: hazard rule scaled by subsidy, risk tolerance and carbon awareness; shared by all behavioural models.
