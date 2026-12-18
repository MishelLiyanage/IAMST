"""Insert the experiments into the paper's Word source. All numbers are computed from the run files.

usage: python build_paper.py <source.docx> <output.docx> <seeds, e.g. 1 or 1,2>
"""
import copy
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fuelabm import metrics as M  # noqa: E402

import docx  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt  # noqa: E402
from docx.text.paragraph import Paragraph  # noqa: E402

src, dst, seed_arg = sys.argv[1], sys.argv[2], sys.argv[3]
SEEDS = [int(x) for x in seed_arg.split(",")]
NS = len(SEEDS)
MODELS = ["cheapest", "statistical", "static", "dynamic"]
LABEL = {"cheapest": "Cheapest rule", "statistical": "A. Statistical", "static": "B. Static LLM", "dynamic": "C. Dynamic LLM"}

# ------------------------------------------------------------------ numbers
runs = {m: [pd.read_csv(ROOT / f"results/runs/{m}__S0__seed{s}__test.csv") for s in SEEDS] for m in MODELS}
metas = {m: [json.loads((ROOT / f"results/runs/{m}__S0__seed{s}__test.meta.json").read_text()) for s in SEEDS] for m in MODELS}


def fuel_share(df, fuel, months):
    return 100 * df[pd.to_datetime(df.date).dt.month.isin(months)].fuel.eq(fuel).mean()


per = {}
for m in MODELS:
    rows = []
    for df in runs[m]:
        r = M.summarise_run(df)
        r["LPG Jan"] = fuel_share(df, "lpg", [1])
        r["LPG May-Jun"] = fuel_share(df, "lpg", [5, 6])
        r["LPG Oct-Dec"] = fuel_share(df, "lpg", [10, 11, 12])
        r["Elec Oct-Dec"] = fuel_share(df, "electricity", [10, 11, 12])
        rows.append(r)
    per[m] = pd.DataFrame(rows)


def v(m, k):
    return per[m][k].mean()


def cell(m, k):
    s = per[m][k]
    return f"{s.mean():.1f}" if NS == 1 else f"{s.mean():.1f} ± {s.std():.1f}"


pol_runs = {}
for p in (ROOT / "results/policies").glob("*.csv"):
    meta = json.loads(p.with_suffix("").with_suffix(".meta.json").read_text())
    pol_runs.setdefault(meta["policy"], []).append(pd.read_csv(p))
POL = ["S0", "S1", "S2a", "S2b", "S3+", "S3-", "S4"]
pol = {}
for k in POL:
    rows = []
    for df in pol_runs[k]:
        r = M.summarise_run(df)
        r["solar"] = 100 * df[df.week.eq(df.week.max())].solar.mean()
        r["structural"] = 100 * (df.forced & ~df.baseline_fuel.isin(["lpg", "electricity"])).mean()
        r["shock"] = 100 * (df.forced & df.baseline_fuel.isin(["lpg", "electricity"])).mean()
        rows.append(r)
    pol[k] = pd.DataFrame(rows)


def pv(k, c):
    return pol[k][c].mean()


calls = {m: sum(x["llm_calls"] for x in metas[m]) for m in ("static", "dynamic")}
invalid = {m: sum(x["llm_invalid"] for x in metas[m]) for m in ("static", "dynamic")}
fallbacks = {m: sum(x["fallbacks"] for x in metas[m]) for m in ("static", "dynamic")}
decided = 100 * pd.concat(runs["static"]).agent_decided.mean()

rob_files = sorted((ROOT / "results/paper/robustness").glob("*.csv"))
rob = None
if len(rob_files) == 4:
    fr = {f.stem.split("__")[1]: pd.read_csv(f) for f in rob_files}
    ref = fr["base"].set_index(["household", "week"]).fuel
    rob = {}
    for k in ["base", "reordered", "reworded", "masked"]:
        d = fr[k].set_index(["household", "week"])
        dec = d.agent_decided
        rob[k] = dict(clean=100 * d.fuel.isin(M.CLEAN).mean(), lpg=100 * d.fuel.eq("lpg").mean(),
                      fire=100 * d.fuel.eq("firewood").mean(), kero=100 * d.fuel.eq("kerosene").mean(),
                      same=100 * d.fuel[dec].eq(ref[dec]).mean(), n=int(dec.sum()))

# ------------------------------------------------------------------ figure
fig_path = ROOT / "results/paper/fig2_fuel_shares.png"
COL = {"lpg": "#2a78d6", "firewood": "#eb6834", "kerosene": "#1baf7a", "electricity": "#eda100", "none": "#8a8a8a"}
STY = {"lpg": "-", "firewood": "--", "kerosene": "-.", "electricity": ":", "none": (0, (1, 3))}
NM = {"lpg": "LPG", "firewood": "Firewood", "kerosene": "Kerosene", "electricity": "Electricity", "none": "Unmet"}
plt.rcParams["font.family"] = "Times New Roman"
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True, sharey=True)
for ax, m in zip(axes.ravel(), MODELS):
    sh = sum(M.weekly_shares(df) for df in runs[m]) / NS
    x = pd.to_datetime(runs[m][0].groupby("week")["date"].first())
    for f in COL:
        ax.plot(x, 100 * sh[f], color=COL[f], ls=STY[f], lw=1.7, label=NM[f])
    ax.set_title(LABEL[m], fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=.6)
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
for ax in axes[:, 0]:
    ax.set_ylabel("Households (%)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, .06, 1, 1))
fig.savefig(fig_path, dpi=250)
plt.close(fig)

# ------------------------------------------------------------------ docx helpers
d = docx.Document(src)
body = d.element.body
orig = list(body)
P = {i: Paragraph(el, d) for i, el in enumerate(orig) if el.tag == qn("w:p")}


def set_text(i, text, lead=None):
    """Replace paragraph text, keeping paragraph and run formatting. lead = bold first run."""
    p = P[i]
    rs = p.runs
    if lead is not None:
        rs[0].text, rs[1].text = lead, text
        extra = rs[2:]
    else:
        rs[0].text = text
        extra = rs[1:]
    for r in extra:
        r._r.getparent().remove(r._r)


def clone(i, text, lead=None, before=None, after=None):
    el = copy.deepcopy(orig[i])
    p = Paragraph(el, d)
    rs = p.runs
    if lead is not None:
        rs[0].text, rs[1].text = lead, text
        extra = rs[2:]
    else:
        rs[0].text = text
        extra = rs[1:]
    for r in extra:
        r._r.getparent().remove(r._r)
    if after is not None:
        after.addnext(el)
    else:
        before.addprevious(el)
    return el


anchor = orig[93]                     # "5. CONCLUSION": the new section goes in front of it
H1 = lambda t: clone(93, t, before=anchor)
H2 = lambda t: clone(91, t, before=anchor)
BODY = lambda t: clone(94, t, before=anchor)
LEAD = lambda a, t: clone(95, t, lead=a, before=anchor)


def table(caption, header, rows, widths):
    t = d.add_table(rows=len(rows) + 2, cols=len(header))
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for e in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        b = OxmlElement(f"w:{e}")
        b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "4"); b.set(qn("w:color"), "808080")
        borders.append(b)
    tblPr.append(borders)
    t.autofit = False
    top = t.rows[0].cells[0].merge(t.rows[0].cells[-1])
    data = [[caption], header] + rows
    for ri, vals in enumerate(data):
        cells = [top] if ri == 0 else t.rows[ri].cells
        for ci, (c, val) in enumerate(zip(cells, vals)):
            if ri > 0:
                c.width = Inches(widths[ci])
            p = c.paragraphs[0]
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ri == 0 or ci > 0 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(val))
            r.font.size = Pt(9); r.font.name = "Times New Roman"; r.bold = ri < 2
            if ri == 1:
                sh = OxmlElement("w:shd"); sh.set(qn("w:fill"), "E7E7E7"); c._tc.get_or_add_tcPr().append(sh)
    for gi, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(widths[gi] * 1440)))
    anchor.addprevious(t._tbl)
    anchor.addprevious(copy.deepcopy(orig[39]))      # spacer paragraph, as after the existing tables


seedtxt = "one seed" if NS == 1 else f"{NS} seeds"
spread = "Values are from a single seed." if NS == 1 else f"Values are means ± standard deviations across {NS} seeds."

# ------------------------------------------------------------------ Section 5
H1("5. EXPERIMENTS AND RESULTS")
H2("5.1 Experimental setup")
BODY("The model was implemented in Python and evaluated in a pilot experiment. The LLM agents use Qwen 2.5 3B Instruct "
     "(Qwen Team, 2024), an open-weight model, served locally through Ollama at temperature 0.7 with JSON-schema-constrained "
     f"output. The behavioural comparison (RQ1) runs 40 synthetic households for the 52 weeks of 2022 with {seedtxt}; all four "
     "models face the same households and the same availability draws. The policy scenarios (RQ2) use the statistical model, "
     "which is cheap to run, with 300 households and five seeds. The statistical model is fitted on the 39 weeks from 4 January "
     "to 3 October 2021, and the threshold θ is the 90th percentile of pre-crisis energy burden. Prompts were not tuned on the test period.")
BODY("HIES microdata were not used in this pilot, so the inputs combine reported values with stated assumptions. Table 5 gives "
     "the status of each input. The results should therefore be read as a test of how the behavioural models and policies "
     "behave under a crisis-like shock sequence, and not as empirical estimates for Sri Lanka.")
table("Table 5: Inputs used in the pilot experiments", ["Input", "Value used", "Status"], [
    ["LPG price, 12.5 kg", "Rs 2,675 (Jan 2022) to Rs 4,910 (Jul 2022); Rs 4,610 (Dec 2022)", "Press reports; September level inferred"],
    ["Kerosene price, per litre", "Rs 87; Rs 340 from 21 Aug 2022; Rs 365 from Nov 2022", "Press reports; November date approximate"],
    ["Electricity price, per kWh", "Rs 10; Rs 22 from 10 Aug 2022", "Date reported; levels assumed"],
    ["Firewood price, per kg", "Rs 15; Rs 25 from Apr; Rs 35 from Jul 2022", "Assumed"],
    ["Weekly probability LPG is unavailable", "0.40–0.85 Jan–Jul; 0.25 Aug; 0.05–0.10 Sep–Dec", "Assumed, shaped on press accounts"],
    ["Baseline fuels, budgets, appliances", "Drawn by sector and income quintile", "Assumed; LPG gradient anchored to reported income pattern"],
    ["Emission factors", "LPG 63.1, kerosene 71.9, wood 112 kg CO₂/GJ; grid 0.6 kg CO₂/kWh", "IPCC (2006) defaults; grid factor assumed"],
], [1.7, 2.75, 1.95])

H2("5.2 RQ1: Behaviour of the statistical, static and dynamic agents")
BODY(f"Figure 2 shows the weekly primary cooking fuel under each model and Table 6 summarises the test year. The agents made a "
     f"choice between two or more feasible fuels in {decided:.0f}% of household-weeks; in the remaining weeks the core determined the outcome. "
     f"The static and dynamic conditions issued {calls['static']:,} and {calls['dynamic']:,} LLM calls respectively, of which "
     f"{100 * (invalid['static'] + invalid['dynamic']) / (calls['static'] + calls['dynamic']):.1f}% returned invalid output and were retried.")

pic_p = copy.deepcopy(orig[32])
for dr in pic_p.findall(".//" + qn("w:r")):
    dr.getparent().remove(dr)
anchor.addprevious(pic_p)
Paragraph(pic_p, d).add_run().add_picture(str(fig_path), width=Inches(6.0))
clone(33, f"Figure 2: Simulated primary cooking fuel by week in the 2022 test period ({'seed 1' if NS == 1 else f'mean of {NS} seeds'}, 40 households).", before=anchor)

keys = [("LPG share, January (%)", "LPG Jan"), ("LPG share, May–June (%)", "LPG May-Jun"), ("LPG share, October–December (%)", "LPG Oct-Dec"),
        ("Electricity share, Oct–Dec (%)", "Elec Oct-Dec"), ("Firewood share, full year (%)", "firewood share (%)"),
        ("Kerosene share, full year (%)", "kerosene share (%)"), ("Clean-fuel share, full year (%)", "clean share (%)"),
        ("Cooking spending (Rs/week)", "spending (Rs/wk)"), ("CO₂ incl. biogenic (kg/week)", "CO2 incl. biogenic (kg/wk)"),
        ("CO₂ excl. biogenic (kg/week)", "CO2 excl. biogenic (kg/wk)"), ("Energy-poor household-weeks (%)", "energy-poor (%)"),
        ("Clean-fuel access gap (pp)", "access gap (pp)"), ("Switch-timing SD within quintile (weeks)", "switch-timing SD (wk)"),
        ("LPG not chosen when feasible, <3 past shortage weeks (%)", "LPG avoided, <3 past shortages (%)"),
        ("LPG not chosen when feasible, ≥3 past shortage weeks (%)", "LPG avoided, >=3 past shortages (%)")]
table("Table 6: Outcomes by behavioural model, scenario S0, 2022", ["Metric"] + [LABEL[m] for m in MODELS],
      [[a] + [cell(m, k) for m in MODELS] for a, k in keys], [2.4, 1.0, 1.0, 1.0, 1.0])
BODY(spread + " LPG avoidance is computed over weeks in which a household that used LPG before the crisis had LPG and at least one other fuel feasible.")

checks = {m: [M.pattern_checks(df) for df in runs[m]] for m in MODELS}
n_ok = sum(all(c.values()) for m in MODELS for c in checks[m])
n_all = NS * len(MODELS)
BODY("Qualitative patterns. Four patterns were checked: LPG use falls in April–July relative to October–December, firewood use rises over "
     "the same months, rural firewood use exceeds urban firewood use, and LPG use recovers after supply returns. "
     + (f"All four patterns appeared in every model{'' if NS == 1 else ' and every seed'}. " if n_ok == n_all else
        f"All four patterns appeared together in {n_ok} of {n_all} model runs. ")
     + "Because the shortage itself is an input, these checks show that the models respond in the expected direction; they do not by "
       "themselves validate any model against the crisis, and they do not discriminate between the models.")
BODY(f"Differences between models. The models differ mainly in what households do with the choices that remain. During May–June the LPG share "
     f"was {v('dynamic', 'LPG May-Jun'):.1f}% for dynamic agents, against {v('static', 'LPG May-Jun'):.1f}% for static agents and "
     f"{v('statistical', 'LPG May-Jun'):.1f}% for the statistical model. In October–December, after supply had returned, the LPG share was "
     f"{v('dynamic', 'LPG Oct-Dec'):.1f}% for dynamic agents, {v('static', 'LPG Oct-Dec'):.1f}% for static agents and "
     f"{v('statistical', 'LPG Oct-Dec'):.1f}% for the statistical model, while the electricity share was {v('dynamic', 'Elec Oct-Dec'):.1f}%, "
     f"{v('static', 'Elec Oct-Dec'):.1f}% and {v('statistical', 'Elec Oct-Dec'):.1f}% respectively. Dynamic agents therefore show a form of "
     "hysteresis: having experienced stock-outs, part of the population moves to an alternative and does not fully return to LPG.")
dl, dh = v('dynamic', 'LPG avoided, <3 past shortages (%)'), v('dynamic', 'LPG avoided, >=3 past shortages (%)')
sl, sh_ = v('static', 'LPG avoided, <3 past shortages (%)'), v('static', 'LPG avoided, >=3 past shortages (%)')
BODY(f"Role of memory. When LPG was feasible, dynamic agents that normally used it chose another fuel in {dl:.1f}% of decisions before they had "
     f"accumulated three shortage weeks and in {dh:.1f}% afterwards. The corresponding rates for static agents, which have no memory, were "
     f"{sl:.1f}% and {sh_:.1f}%. The much higher level of avoidance is attributable to the memory and reflection components, since the two "
     "conditions are otherwise identical. The increase from the first rate to the second is less informative: it also appears in part for the "
     "static agents, and accumulated shortage weeks are confounded with the price rises later in the year.")
tsd = {m: v(m, 'switch-timing SD (wk)') for m in MODELS}
BODY(f"Hypotheses. H1 concerns error against observed data. No public series of 2022 cooking-fuel shares at sufficient resolution was found, so "
     f"H1 remains untested. H2 is only partly supported: dynamic agents depend strongly on experience, as described above, but the LLM conditions "
     f"did not show more within-group variation in switching time than the statistical model (mean within-quintile SD of {tsd['static']:.1f} weeks "
     f"for static agents, {tsd['dynamic']:.1f} for dynamic agents and {tsd['statistical']:.1f} for the statistical model). This is consistent with "
     "switching time being driven largely by the common supply shock.")

H2("5.3 RQ2: Policy scenarios")
BODY("Table 7 reports the policy scenarios under the statistical model. All scenarios share the same households and, except where S2a removes "
     "supply limits by design, the same availability draws.")
table("Table 7: Policy scenarios, statistical model, 300 households, mean of five seeds",
      ["Scenario", "Clean fuel (%)", "Spending (Rs/wk)", "Fossil CO₂ (kg/wk)", "Energy-poor (%)", "Access gap (pp)", "Solar adopters (%)"],
      [[n] + [f"{pv(k, c):.1f}" for c in ["clean share (%)", "spending (Rs/wk)", "CO2 excl. biogenic (kg/wk)", "energy-poor (%)", "access gap (pp)", "solar"]]
       for k, n in zip(POL, ["S0 Baseline", "S1 Targeted LPG support", "S2a LPG price +50%, no supply limits", "S2b LPG price +50%, supply limits",
                             "S3+ Solar subsidy 40%", "S3− No solar subsidy", "S4 Carbon levy 20%"])],
      [1.75, 0.78, 0.82, 0.78, 0.78, 0.75, 0.74])
BODY(f"Targeted support (S1) moved outcomes in the direction of H3 but by little: the clean-fuel share changed from {pv('S0', 'clean share (%)'):.1f}% to "
     f"{pv('S1', 'clean share (%)'):.1f}% and the access gap from {pv('S0', 'access gap (pp)'):.1f} to {pv('S1', 'access gap (pp)'):.1f} percentage points. "
     "A price discount cannot help households that do not own an LPG stove or cannot find a cylinder, and most low-income households in the synthetic "
     "population are in the first group. The part of H3 concerning differences across behavioural models was not tested.")
BODY(f"The S2 pair separates price from availability. With the same 50% price rise, the clean-fuel share is {pv('S2a', 'clean share (%)'):.1f}% when supply is "
     f"unconstrained and {pv('S2b', 'clean share (%)'):.1f}% when the shortage is imposed, a difference of {pv('S2a', 'clean share (%)') - pv('S2b', 'clean share (%)'):.1f} "
     f"points, whereas adding the price rise to the constrained baseline changes it by only {abs(pv('S2b', 'clean share (%)') - pv('S0', 'clean share (%)')):.1f} points. "
     "In this model, availability and not price is the binding constraint on clean cooking during the crisis. Unconstrained supply also widens the access gap "
     f"to {pv('S2a', 'access gap (pp)'):.1f} points, because higher-income households are better placed to use the restored supply.")
BODY(f"A 20% levy on fossil cooking fuels (S4) raised mean spending from Rs {pv('S0', 'spending (Rs/wk)'):.0f} to Rs {pv('S4', 'spending (Rs/wk)'):.0f} per week and "
     f"the energy-poor share from {pv('S0', 'energy-poor (%)'):.1f}% to {pv('S4', 'energy-poor (%)'):.1f}%, for a reduction in fossil CO₂ of "
     f"{pv('S0', 'CO2 excl. biogenic (kg/wk)') - pv('S4', 'CO2 excl. biogenic (kg/wk)'):.2f} kg per household-week. Changing the solar subsidy moved end-of-year "
     f"adoption between {pv('S3-', 'solar'):.1f}% and {pv('S3+', 'solar'):.1f}%, with no material effect on cooking outcomes within one year; solar adoption is "
     "governed by an assumed hazard rule, so this range is illustrative.")
BODY(f"The experiments also expose a measurement issue. Under the definition in Section 3.4, {pv('S0', 'forced fallback (%)'):.1f}% of household-weeks in S0 are forced "
     f"to firewood or kerosene or left without a feasible fuel. Of these, {pv('S0', 'structural'):.1f} percentage points come from households that already cooked "
     f"with firewood or kerosene before the crisis (structural) and {pv('S0', 'shock'):.1f} points from households that previously used a clean fuel (shock-induced). "
     "Studies of crisis impacts should report the two separately, since a single energy-poverty flag is dominated by pre-existing conditions.")

H2("5.4 RQ3: Prompt sensitivity and memorisation masking")
if rob:
    BODY("The static agents were rerun with 10 households for the first 30 weeks of the test year (January to July, which contains the shortage) under four prompt variants: the base prompt, reversed option order, "
         "reworded instructions, and a masked prompt in which fuel names are replaced by arbitrary labels with short neutral descriptions. Households, "
         "availability and sampling seeds were held fixed (one seed).")
    table("Table 8: Sensitivity of static LLM agents to the prompt (10 households, January–July 2022, one seed)",
          ["Prompt variant", "LPG (%)", "Firewood (%)", "Kerosene (%)", "Clean fuel (%)", "Same choice as base (%)"],
          [[n] + [f"{rob[k][c]:.1f}" for c in ["lpg", "fire", "kero", "clean", "same"]]
           for k, n in [("base", "Base"), ("reordered", "Reversed option order"), ("reworded", "Reworded instructions"), ("masked", "Masked fuel names")]],
          [1.8, 0.85, 0.95, 0.95, 0.95, 0.9])
    sp = max(rob[k]["clean"] for k in rob) - min(rob[k]["clean"] for k in rob)
    BODY(f"Agreement is computed over the {rob['base']['n']} household-weeks in which the agent had more than one feasible fuel. Relative to the base prompt, "
         f"reversing the options left {rob['reordered']['same']:.1f}% of choices unchanged, rewording {rob['reworded']['same']:.1f}% and masking {rob['masked']['same']:.1f}%. "
         f"The clean-fuel share over the period varied by {sp:.1f} percentage points across the four variants. The masked condition removes fuel names but also removes "
         "semantic information that a household would legitimately use, so a difference from the base condition is not by itself evidence of memorisation. "
         "Model choice was not varied in this pilot.")
else:
    BODY("Prompt variants (reversed option order, reworded instructions) and a masked variant with anonymised fuel labels are implemented as described in "
         "Section 4.4. Their systematic evaluation, together with a comparison across LLMs, is left to the full-scale study.")

# ------------------------------------------------------------------ revisions to existing text
set_text(3, "Many households in Sri Lanka reportedly had to change how they cook when liquefied petroleum gas (LPG) became scarce and costly during the "
            "2022 economic crisis. Conventional agent-based models usually describe such choices with fixed decision rules, while generative agent-based models "
            "that use large language models (LLMs) are seldom validated. This paper develops and pilots a hybrid generative agent-based model of household "
            "cooking-fuel switching, in which a deterministic core handles prices, supply, budgets and emissions and agents choose among the fuels that remain "
            "feasible. A statistical choice model, LLM agents with fixed profiles and LLM agents with memory and reflection are compared under a 2022 shock "
            "sequence built from reported prices and assumed availability. All models reproduce the documented direction of switching. Agents with memory show "
            f"hysteresis: LPG accounts for {v('dynamic', 'LPG Oct-Dec'):.0f}% of cooking in October–December against {v('static', 'LPG Oct-Dec'):.0f}% for agents "
            "without memory, because some households do not return to LPG after supply is restored. Policy experiments indicate that fuel availability "
            "constrains clean cooking far more than price does, and that targeted LPG price support has little effect during a shortage. The results come from "
            "a pilot with partly assumed inputs and are not yet empirical estimates; a protocol for full validation is provided.")
set_text(8, "This paper develops a hybrid generative ABM of household cooking-fuel switching, uses Sri Lanka’s 2022 crisis as its case, and reports a pilot "
            "experimental evaluation. A deterministic core handles prices, supply, budgets and emissions, so the LLM only decides among options that are feasible. "
            "Three behavioural models are compared under identical conditions: a statistical fuel-choice model, LLM agents with fixed profiles (static), and LLM "
            "agents that keep a memory of earlier shortages and periodically reflect on it (dynamic). The paper addresses three research questions:")
set_text(9, " How do LLM agents with memory and reflection differ from a statistical model and from static LLM agents in reproducing household fuel switching "
            "during a crisis period?", lead="RQ1.")
clone(16, "A working implementation and pilot experiments that compare the behavioural models and the policy scenarios under a common shock sequence.", after=orig[16])
set_text(17, " The experiments are a pilot: they use a small open-weight LLM, a modest number of households and seeds, and inputs that are partly assumed "
             "(Table 5). They support conclusions about how the models behave relative to one another, not quantitative estimates for Sri Lanka. Section 2 reviews "
             "related work, Section 3 describes the model and data, Section 4 sets out the validation and evaluation protocol, Section 5 reports the experiments, "
             "and Section 6 concludes.", lead="Scope of this paper.")
set_text(30, "3. MODEL AND DATA")
set_text(35, "The case is household cooking in Sri Lanka. Cooking is the primary decision, with four fuels: LPG, firewood, kerosene and electricity. Rooftop solar "
             "adoption is treated as a secondary, less frequent decision, and backup power is left to future work. Wind power is excluded because it is not a realistic "
             "household option in this setting; this is a scope decision. Households are grouped into the urban, rural and estate sectors used in Sri Lankan household "
             "statistics (Rajmohan & Weerahewa, 2007), which the national household survey also reports as a sector variable (Department of Census and Statistics "
             "[DCS], 2022). The time step is one week, which matches the time scale at which shortages and queues were reported in the press. The calibration window "
             "is the 39 weeks from 4 January 2021 and the test window is the 52 weeks from 3 January 2022.")
set_text(40, "Synthetic households are drawn so that sector and income-group totals match specified marginals, using iterative proportional fitting. The full "
             "configuration uses 300 households, which keeps cost manageable while leaving enough households for comparisons by sector and income group; the LLM "
             "pilot uses 40. The marginals used in the pilot are assumed (Table 5) and are to be replaced by census and survey values in the full study.")
set_text(67, "Ablations of condition C remove reflection (memory only), remove retrieval (reflection only), or shorten the memory window. They are implemented but "
             "not evaluated in this pilot. A rule-based agent that picks the cheapest feasible fuel provides a reference.")
set_text(69, "Every scenario uses the same households and random seeds. Table 3 lists the scenarios. In the pilot they are run with the statistical model; the "
             "magnitudes used are a 30% LPG discount for the two lowest quintiles (S1), a 50% LPG price rise from week 9 (S2), a solar subsidy of 40% or 0% against "
             "an assumed 20% baseline (S3) and a 20% levy on LPG and kerosene (S4).")
set_text(74, "Weeks are divided into a calibration period before the crisis and a held-out test period that covers the crisis. The statistical model is fitted and "
             "the energy-burden threshold is set on the calibration period only. No test-period outcomes are used to tune prompts or parameters. In the pilot, the "
             "unobserved attributes (carbon awareness, risk tolerance, budget buffer) are drawn from assumed distributions; calibrating them is part of the full study. "
             "Because HIES 2019 is a cross-section, pre-crisis calibration can mainly fit cross-sectional fuel shares and their relation to income, sector and prices.")
set_text(76, "Table 4 lists the metrics. We did not find a public series of crisis-period fuel shares with enough resolution to compute fuel-share or timing error "
             "against observations, so validation in this paper is limited to qualitative pattern matching. The error metrics are implemented and can be applied "
             "when such a series becomes available.")
set_text(80, "The following hypotheses were specified before the experiments were run; Section 5 reports how far the pilot can test them. H1: dynamic agents will "
             "show lower fuel-share and timing error than static agents in the test period. H2: both LLM conditions will show more variation in switching timing within "
             "an income group than the statistical model, and the dynamic condition will depend more strongly on past shortages. H3: targeted LPG support will reduce "
             "firewood and kerosene use and the clean-fuel access gap among lower-income households, with the size of the effect differing across behavioural models.")
set_text(92, "The experiments use synthetic households, published price reports and stated assumptions. No personal data were used and no new data were collected from "
             "people. A household recall survey, which could check which fuels households switched to and when, is outside the scope of this paper and would need ethics "
             "approval before use.")
set_text(93, "6. CONCLUSION")
set_text(94, "This paper developed and piloted a hybrid generative agent-based model of household cooking-fuel switching, using Sri Lanka’s 2022 crisis as the case. "
             "Under a common shock sequence, a statistical model, static LLM agents and memory-equipped LLM agents all produced the documented direction of switching, "
             "but they differed in recovery: agents with memory were considerably less willing to return to LPG once it was available again. This suggests that models "
             "without experience-dependent behaviour may overstate how quickly clean-fuel use rebounds after a supply crisis. The policy experiments suggest that "
             "securing supply matters more than price support while a shortage lasts, and that energy-poverty measures should separate structural from shock-induced "
             "reliance on polluting fuels.")
set_text(95, " First, weekly availability, population marginals and some price levels are assumed, and no crisis-period fuel-share series was available, so the results "
             f"are not validated estimates for Sri Lanka. Second, the LLM comparison uses one small model, 40 households and {seedtxt}, and differences between models "
             "have not been tested for statistical significance. Third, several agent attributes are unobserved and were not calibrated. Fourth, LLM behaviour depends on "
             "the model version and prompts and may reflect memorised knowledge. Fifth, the policy scenarios were run with the statistical model only. Sixth, the study "
             "covers one country and one episode, and the literature review is not exhaustive.", lead="Limitations.")
set_text(96, " The next stage is to replace the assumed inputs with HIES microdata and a documented availability series, scale the LLM comparison to 300 households "
             "and more seeds, run the ablations and a comparison across LLMs, and run the policy scenarios with memory-equipped agents. A household recall survey, if "
             "ethics approval is obtained, would provide the finer validation target that is currently missing.", lead="Future work.")

# references, in alphabetical position
clone(98, "Daily News (2021, October 11). Litro Gas prices revised. https://archives1.dailynews.lk/2021/10/11/local/261613/litro-gas-prices-revised. Accessed 16 Dec 2026.", after=orig[101])
clone(98, "Intergovernmental Panel on Climate Change (2006). 2006 IPCC guidelines for national greenhouse gas inventories: Volume 2, Energy. Hayama: Institute for Global Environmental Strategies.", after=orig[106])
a = clone(98, "News 1st (2022a, August 8). Litro Gas reduces price of 12.5 kg cylinder. https://www.newsfirst.lk/2022/08/08/litro-gas-reduces-price-of-12-5-kg-cylinder/. Accessed 16 Dec 2026.", after=orig[109])
clone(98, "News 1st (2022b, August 21). Sri Lanka hikes kerosene prices. https://www.newsfirst.lk/2022/08/21/sri-lanka-hikes-kerosene-prices/. Accessed 16 Dec 2026.", after=a)
clone(98, "Qwen Team (2024). Qwen2.5 technical report. arXiv preprint arXiv:2412.15115.", after=orig[110])

# cite the price sources where the inputs are introduced
for para in d.paragraphs:
    if para.text.startswith("HIES microdata were not used in this pilot"):
        para.runs[0].text += " Price steps are taken from press reports, including Daily News (2021) and News 1st (2022a, 2022b)."

d.save(dst)
print("saved", dst, "| seeds:", SEEDS, "| RQ3 included:", rob is not None)
for m in MODELS:
    print(m, {k: round(x, 1) for k, x in per[m].mean().items()})
