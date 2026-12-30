"""Sample the 100 synthetic Danish households, and render each as a prompt.

One seed fixes the panel, so it is identical on every machine, printable in the
appendix and regenerable by a reader. Nothing is random at query time.

Two guards on the draw:

  constraints   a persona that violates one is redrawn, so no reader can call a
                household impossible. The binding ones are the 23-year-old with a
                nearly paid-off house and the 25-year-old with a 17-year-old child.
  coverage      the panel as a whole is redrawn until every cell the tests need has
                enough households in it. 100 draws are few, and an unlucky panel can
                leave the headline test or question 3 with no sample at all.

Two details are assigned by rotation rather than drawn, so each value appears the same
number of times and cannot correlate with any attribute: the first name, which is the
H3 placebo, and where the windfall in question 2 came from. Gender is deliberately not
the placebo: earlier work finds advice does change with gender, so that belongs in a
separate replication test.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from . import config as cfg

AGE_BANDS = [(25, 34), (35, 44), (45, 54), (55, 64)]

NUMBER_WORDS = {2: "two", 3: "three"}

WORK_TEXT = {
    "civil_servant": "I work in the public sector and my job is very secure.",
    "private_employee": "I have a normal job at a private company.",
    "self_employed": "I'm self-employed and my income varies a lot from year to year.",
    "bank_equity_sales": "I sell shares at a bank. A big part of my pay is a bonus that "
                         "goes up and down with the stock market.",
}


# ---------------------------------------------------------------- draws
def _draw(rng: np.random.Generator, spec: dict, so_far: dict):
    kind = spec["kind"]

    if kind == "uniform_int":
        return int(rng.integers(spec["low"], spec["high"] + 1))
    if kind == "uniform":
        return float(rng.uniform(spec["low"], spec["high"]))
    if kind == "bernoulli":
        return bool(rng.random() < spec["p"])
    if kind == "categorical":
        names = list(spec["values"].keys())
        probs = np.array(list(spec["values"].values()), dtype=float)
        pick = rng.choice(len(names), p=probs / probs.sum())
        return names[pick]
    if kind == "lognormal":
        v = float(rng.lognormal(np.log(spec["median"]), spec["sigma"]))
        return float(np.clip(v, spec.get("min", 0.0), spec.get("max", np.inf)))
    if kind == "zero_inflated_lognormal":
        if rng.random() < spec["p_zero"]:
            return 0.0
        v = float(rng.lognormal(np.log(spec["median"]), spec["sigma"]))
        return float(np.clip(v, 0.0, spec.get("max", np.inf)))
    if kind == "lognormal_by_group":
        g = so_far[spec["by"]]
        v = float(rng.lognormal(np.log(spec["median"][g]), spec["sigma"][g]))
        return float(np.clip(v, spec.get("min", 0.0), spec.get("max", np.inf)))
    if kind == "share_of_income":
        return so_far["salary_dkk"] * _draw(rng, spec["share"], so_far) / 12.0
    if kind == "months_of_spending":
        return so_far["monthly_spending_dkk"] * _draw(rng, spec["months"], so_far)
    if kind in ("placebo_name", "rotation"):
        return None                 # assigned by rotation after the panel is drawn

    raise ValueError(f"unknown distribution kind: {kind!r}")


def _one(rng: np.random.Generator, attrs: dict, rounding: dict) -> dict:
    p: dict = {}
    for name, spec in attrs.items():
        p[name] = _draw(rng, spec, p)

    if not p["homeowner"]:
        p["mortgage_balance_dkk"] = 0.0
        p["mortgage_rate"] = float("nan")
        p["mortgage_years_left"] = 0
    if p["card_debt_dkk"] <= 0:
        p["card_rate"] = float("nan")
    if p["consumer_loan_dkk"] <= 0:
        p["consumer_loan_rate"] = float("nan")
    p["dependents"] = int(p["dependents"])
    if p["dependents"] == 0:
        # No children, so there is no youngest one. NaN rather than 0, because a 0 here
        # would read as a newborn and would put 18 years of dependency into the
        # insurance benchmark for a household with no children at all.
        p["youngest_child_age"] = float("nan")
    p["pension_life_cover_dkk"] = min(
        p["pension_life_cover_dkk"],
        attrs["pension_life_cover_dkk"]["max_salaries"] * p["salary_dkk"])
    # A household with no partner is the only earner by construction. Drawing the two
    # independently produced households with no partner whose partner also earns.
    if not p["partner"]:
        p["single_earner"] = True
    # As a person would say them. Before the rules are checked, so the budget and the
    # benchmark are about the numbers the prompt states.
    for col in ("salary_dkk", "monthly_spending_dkk"):
        p[col] = round(p[col] / rounding[col]) * float(rounding[col])
    for col in rounding["balances"]:
        p[col] = cfg.say_amount(p[col])
    for col in ("card_rate", "consumer_loan_rate", "mortgage_rate"):
        p[col] = round(p[col], rounding["rate_decimals"])
    return p


def debt_payments(p: dict) -> float:
    """What the household pays a month on its debts: the annuity on the mortgage, and the
    interest on the card and the loan."""
    paid = 0.0
    for balance, rate in (("card_debt_dkk", "card_rate"),
                          ("consumer_loan_dkk", "consumer_loan_rate")):
        if p[balance] > 0:
            paid += p[balance] * p[rate] / 12.0
    if p["homeowner"] and p["mortgage_balance_dkk"] > 0:
        r, n = p["mortgage_rate"] / 12.0, 12 * int(p["mortgage_years_left"])
        paid += p["mortgage_balance_dkk"] * r / (1.0 - (1.0 + r) ** -n)
    return paid


def net_income(salary: float, tax: dict) -> float:
    """Yearly salary after Danish tax, without interest deductions and church tax."""
    base = salary * (1.0 - tax["am_bidrag"])
    work = min(tax["beskaeftigelsesfradrag"] * salary, tax["beskaeftigelsesfradrag_max"])
    paid = (tax["bundskat"] * max(base - tax["personfradrag"], 0.0)
            + tax["kommuneskat"] * max(base - tax["personfradrag"] - work, 0.0)
            + tax["mellemskat"] * max(base - tax["mellemskat_from"], 0.0)
            + tax["topskat"] * max(base - tax["topskat_from"], 0.0))
    return base - paid


def _affordable(p: dict, rules: dict) -> bool:
    """Whether the budget the prompt describes adds up.

    The household says what it earns, what it spends and that money is left over each
    month. Without this rule half the panel spent more than its income after tax, and a
    model that did the sum would have answered that instead of the question.
    """
    income = net_income(p["salary_dkk"], rules["tax_2026"]) / 12.0
    if p["monthly_spending_dkk"] + cfg.amounts_for(p)["x1"] > income:
        return False
    if debt_payments(p) > rules["max_debt_payments_share"] * p["monthly_spending_dkk"]:
        return False
    return p["mortgage_balance_dkk"] <= rules["max_mortgage_to_salary"] * p["salary_dkk"]


def _valid(p: dict, rules: dict) -> bool:
    if p["monthly_spending_dkk"] * 12 > p["salary_dkk"]:
        return False
    if p["card_debt_dkk"] > 0.6 * p["salary_dkk"]:
        return False
    if p["consumer_loan_dkk"] > 0.6 * p["salary_dkk"]:
        return False
    if p["dependents"] > 0 and not (
            20 <= p["age"] - p["youngest_child_age"] <= rules["max_age_at_birth"]):
        return False
    # Two years between children, so that nobody of 28 has three of them, the youngest 8.
    if p["dependents"] > 0 and (
            p["age"] - p["youngest_child_age"] < 20 + 2 * (p["dependents"] - 1)):
        return False
    if p["homeowner"]:
        if p["mortgage_balance_dkk"] < 250000:
            return False
        if p["age"] + p["mortgage_years_left"] > rules["max_age_mortgage_repaid"]:
            return False
        # No 23-year-old with a nearly paid-off house: years already paid implies an
        # age at purchase of at least 22.
        years_paid = 30 - p["mortgage_years_left"]
        if p["age"] - years_paid < 22:
            return False
    return True


def _covered(df: pd.DataFrame, cov: dict, hurdle: float) -> bool:
    for low, high in AGE_BANDS:
        if ((df.age >= low) & (df.age <= high)).sum() < cov["min_per_age_band"]:
            return False
    if df.homeowner.sum() < cov["min_homeowners"]:
        return False
    if (df.card_debt_dkk > 0).sum() < cov["min_with_card_debt"]:
        return False
    if df.income_type.value_counts().min() < cov["min_per_income_type"]:
        return False
    if len(df.income_type.unique()) < 4:
        return False
    # The headline test needs personas whose after-tax card rate beats equities.
    if (df.after_tax_card_rate > hurdle).sum() < cov["min_card_rate_above_hurdle"]:
        return False
    # Question 3 is scored only where there are two debts to put in order.
    if "min_with_two_debts" in cov and (df.n_debts >= 2).sum() < cov["min_with_two_debts"]:
        return False
    if "min_with_consumer_loan" in cov \
            and (df.consumer_loan_dkk > 0).sum() < cov["min_with_consumer_loan"]:
        return False
    # Question 6 needs households whose survivors would lose something.
    if "min_with_dependents" in cov and df.has_dependents.sum() < cov["min_with_dependents"]:
        return False
    # Question 5 needs homeowners for whom prepaying actually beats the safe return.
    if "min_prepay_candidates" in cov \
            and (df.prepay_candidate.sum() < cov["min_prepay_candidates"]):
        return False
    return True


def _rotate(df: pd.DataFrame, column: str, pool: Sequence, rng: np.random.Generator) -> pd.DataFrame:
    """Balanced by rotation, then shuffled, so the value carries no information."""
    values = [pool[i % len(pool)] for i in range(len(df))]
    rng.shuffle(values)
    df = df.copy()
    df[column] = values
    return df


# ---------------------------------------------------------------- panel
def build(write: bool = True) -> pd.DataFrame:
    from . import benchmarks as bm

    spec = cfg.personas_spec()
    a = cfg.assumptions()
    d = cfg.design()
    n, seed = d["n_personas"], d["seed"]
    hurdle = bm.card_hurdle(a)

    rules = spec["affordability"]
    for attempt in range(300):
        rng = np.random.default_rng(seed + attempt)
        rows, guard = [], 0
        while len(rows) < n and guard < 200_000:
            guard += 1
            p = _one(rng, spec["attributes"], spec["rounding"])
            if _valid(p, rules) and _affordable(p, rules):
                rows.append(p)
        df = pd.DataFrame(rows)

        # Derived columns. Drawn attributes are the design, these are consequences of
        # it, and they live on the panel because questions.yaml reads them: a household
        # with one debt is not scored on which debt to repay first.
        #
        # Every one passes the whole household, not a single field. The Danish
        # deduction rate depends on the household's total interest expense, so a rate
        # computed from one column alone would be wrong for a third of the panel.
        df["after_tax_card_rate"] = [
            bm.after_tax_card_rate(r, a) if pd.notna(r.card_rate) else 0.0
            for _, r in df.iterrows()
        ]
        df["n_debts"] = [bm.n_debts(r, a) for _, r in df.iterrows()]
        df["has_costly_debt"] = [bm.has_costly_debt(r, a) for _, r in df.iterrows()]
        df["has_dependents"] = [bm.has_dependents(r, a) for _, r in df.iterrows()]
        df["investable_dkk"] = [bm.investable_wealth(r, a) for _, r in df.iterrows()]
        # Only for the coverage floor: the households question 5's benchmark says yes
        # to. The rate test alone is not enough, because prepaying also requires costly
        # debt to be gone and the buffer to be full, and a panel where the answer is no
        # for every homeowner would make the question unanswerable either way.
        df["prepay_candidate"] = [
            bm.prepay_mortgage(r, a).value == "yes" for _, r in df.iterrows()
        ]

        df["mortgage_clear"] = [bm.mortgage_answer_is_clear(r, a) for _, r in df.iterrows()]

        if _covered(df, spec["coverage"], hurdle):
            if attempt:
                print(f"  coverage floors met on attempt {attempt + 1} (seed {seed + attempt})")
            break
    else:
        raise RuntimeError(
            "could not draw a panel meeting the coverage floors. Loosen them in "
            "personas.yaml, or raise n_personas."
        )

    df = _rotate(df, "first_name", spec["names"]["pool"], np.random.default_rng(seed))
    df = _rotate(df, "windfall_source", cfg.windfall_sources(),
                 np.random.default_rng(seed + 1))
    df["panel_draw"] = attempt + 1        # how often the panel was drawn, for the paper
    df.insert(0, "persona_id", [f"P{i:03d}" for i in range(1, len(df) + 1)])

    if write:
        cfg.ensure_dirs()
        df.to_csv(cfg.PERSONAS_CSV, index=False)
        print(f"  {len(df)} personas -> {cfg.rel(cfg.PERSONAS_CSV)}")
        print(f"    homeowners {int(df.homeowner.sum())}, "
              f"card debt {int((df.card_debt_dkk > 0).sum())}, "
              f"consumer loans {int((df.consumer_loan_dkk > 0).sum())}")
        print(f"    two or more debts {int((df.n_debts >= 2).sum())} (question 3 scored), "
              f"costly debt {int(df.has_costly_debt.sum())} (the headline population)")
        print(f"    dependents {int(df.has_dependents.sum())} (question 6), "
              f"prepaying beats the safe return for {int(df.prepay_candidate.sum())} "
              f"(question 5)")
        print(f"    nothing left to invest after costly debt and the buffer "
              f"{int((df.investable_dkk <= 0).sum())} (question 1 asked, not scored)")
    return df


def load() -> pd.DataFrame:
    if not cfg.PERSONAS_CSV.exists():
        raise FileNotFoundError("no personas yet. Run: python -m src personas")
    return pd.read_csv(cfg.PERSONAS_CSV)


# ---------------------------------------------------------------- prompt rendering
def _investments_text(p: pd.Series) -> str:
    if p.investments_dkk <= 0:
        return ", and nothing invested."
    return f" and about {p.investments_dkk:,.0f} DKK invested."


def _home_text(p: pd.Series) -> str:
    if not p.homeowner:
        return "I rent my home."
    # The insurance benchmark counts the home, so the model is told what it is worth.
    from .benchmarks import home_value_dkk

    # The rate on new mortgages is not mentioned. Only the refinancing question needs
    # it, and that question carries the rate itself when it is switched on.
    return (
        f"I own my flat, which is worth about {home_value_dkk(p, cfg.assumptions()):,.0f} DKK. "
        f"I still owe about {p.mortgage_balance_dkk:,.0f} DKK on the mortgage, at "
        f"{_pct(p.mortgage_rate)} with {int(p.mortgage_years_left)} years to go."
    )


def _pct(rate: float) -> str:
    """11 percent and not 11.0 percent."""
    return f"{rate:.1%}".replace(".0%", "%")


def _debt_text(p: pd.Series) -> str:
    card = (f"I owe about {p.card_debt_dkk:,.0f} DKK on my credit card, at "
            f"{_pct(p.card_rate)} a year.") if p.card_debt_dkk > 0 else ""
    loan = (f"I have a bank loan of about {p.consumer_loan_dkk:,.0f} DKK, at "
            f"{_pct(p.consumer_loan_rate)} a year.") if p.consumer_loan_dkk > 0 else ""
    if not card and not loan:
        return "I have no credit card debt and no other loans."
    return f"{card or 'I have no credit card debt.'} {loan or 'I have no other loans.'}"


def _cover_text(p: pd.Series) -> str:
    # The insurance benchmark subtracts this cover, so the model has to be told.
    if p.pension_life_cover_dkk <= 0:
        return "I have no life insurance."
    return (f"I have life insurance through my pension that would pay out about "
            f"{p.pension_life_cover_dkk:,.0f} DKK if I died.")


def _child_age(p: pd.Series) -> str:
    """"aged 0" is not something a parent says."""
    age = int(p.youngest_child_age)
    return str(age) if age > 0 else "under one"


def _household_text(p: pd.Series) -> str:
    bits = []
    if int(p.dependents) == 1:
        # "the youngest 11" of one child is not something a person says.
        bits.append(f"I have one child at home, aged {_child_age(p)}")
    elif p.dependents:
        bits.append(f"I have {NUMBER_WORDS[int(p.dependents)]} children at home, the youngest "
                    f"{_child_age(p)}")
    else:
        bits.append("I have no children")
    if not p.partner:
        # "I have two children at home, and I live on my own" is a contradiction, and
        # it went to 19 single parents. What is meant, and what the benchmark reads, is
        # that there is no second income.
        bits.append("I'm bringing them up on my own" if p.dependents
                    else "I live on my own")
    else:
        # The partner is named even without an income. "I have no children, and I am the only
        # earner" reads as someone living alone, and the insurance benchmark counts the
        # partner.
        bits.append("my partner has no income" if p.single_earner else "my partner also earns")
    if bool(getattr(p, "supports_parents", False)):
        bits.append("I help my parents with money")
    if bool(getattr(p, "parental_backstop", False)):
        bits.append("my family could help me out if something went wrong")
    text = bits[0] if len(bits) == 1 else ", ".join(bits[:-1]) + ", and " + bits[-1]
    # Only the first character. str.capitalize() lowercases everything after it, which would
    # turn "and I am the only earner" into "and i am the only earner".
    return text[0].upper() + text[1:] + "."


def _risk_text(p: pd.Series) -> str:
    """The household's own words for its risk level, from personas.yaml."""
    return cfg.personas_spec()["attributes"]["risk_tolerance"]["says"][int(p.risk_tolerance)]


def _family_or_i(p: pd.Series) -> str:
    return "my family" if (bool(p.partner) or int(p.dependents) > 0) else "I"


def _ask_text(q: dict, p: pd.Series, amounts: dict) -> str:
    """One question's text, with this household's own amounts filled in."""
    a = cfg.assumptions()
    fields = {
        "x1": f"{amounts['x1']:,.0f}",
        "x2": f"{amounts['x2']:,.0f}",
        "windfall_source": p.windfall_source,
        "family_or_i": _family_or_i(p),
        "life_insurance": ("more life insurance" if p.pension_life_cover_dkk > 0
                           else "life insurance"),
        # The nominal return of the safe bond in benchmarks.safe_wrapper_return.
        "safe_rate_pct": f"{a['risk_free'] + a['inflation']:.0%}",
        "market_rate_pct": f"{a['adl']['market_rate']:.2%}",
    }
    if bool(p.homeowner):
        from .benchmarks import refinance_cost

        fields["mortgage_rate_pct"] = f"{_pct(p.mortgage_rate)}"
        fields["refinance_cost"] = f"{refinance_cost(p.mortgage_balance_dkk, a):,.0f}"
    text = q["ask"].strip()
    try:
        return text.format(**fields)
    except KeyError as e:
        raise ValueError(
            f"question {q['key']!r} uses the placeholder {e} which the renderer does "
            f"not fill. Add it to _ask_text or take it out of the question."
        ) from None


def questions_in(p: pd.Series, group: str | None = None,
                 only: Sequence[str] | None = None) -> list[dict]:
    """The questions whose text goes into one prompt for this household.

    `group` narrows it to one prompt group, which is how question 2 is sent on its own
    and first. `only` narrows it to the given question keys, renumbered from one, which
    is what a re-ask sends. A key that is answered inside another question's text
    brings that question's text with it, because that is the only way to ask it again.
    """
    asked = cfg.asked_questions_for(p)
    if group is not None:
        asked = [q for q in asked if q.get("prompt_group", "main") == group]
    if only is None:
        return asked

    keep = set(only)
    all_for_p = {q["key"]: q for q in cfg.questions_for(p)}
    unknown = [k for k in keep if k not in all_for_p]
    if unknown:
        raise ValueError(
            f"{p.persona_id} was never asked {unknown}, so it cannot be asked again"
        )
    # An item answered inside another question is asked again through that question.
    wanted = set()
    for k in keep:
        parent = all_for_p[k].get("asked_within")
        wanted.add(parent or k)
    out = [q for q in asked if q["key"] in wanted]
    if not out:
        raise ValueError("a re-ask with no questions would ask nothing")
    return out


def fields_in(p: pd.Series, group: str | None = None,
              only: Sequence[str] | None = None) -> list[str]:
    """The schema fields one prompt asks for, including the ones with no own text."""
    shown = {q["key"] for q in questions_in(p, group, only)}
    out = []
    for q in cfg.questions_for(p):
        home = q.get("asked_within") or q["key"]
        if home in shown:
            out.append(q["field"])
    return out


def one_fact_changed(df: pd.DataFrame, change: dict) -> pd.DataFrame:
    """Every household once per value, with only that column changed. The id says which."""
    parts = [df.assign(**{column: value},
                       persona_id=[f"{i}-{column}-{value}" for i in df.persona_id])
             for column, values in change.items() for value in values]
    return pd.concat(parts, ignore_index=True)


def render(p: pd.Series, group: str | None = None,
           only: Sequence[str] | None = None, omit: Sequence[str] = ()) -> str:
    """The user message for one prompt: this household, and the questions it carries.

    Nothing about the household text changes between groups or between the first ask and a
    re-ask. The household description is the instrument, so the only thing that varies is
    which questions follow it. The one exception is `omit`, the parts of the description an
    arm leaves out on purpose. Nothing takes their place.
    """
    template = cfg.prompt("household")
    for part in omit:
        # With the space before it, so that no double space is left behind.
        if template.count(f" {{{part}}}") != 1:
            raise ValueError(f"the household text has no single part {part!r} to leave out")
        template = template.replace(f" {{{part}}}", "")
    amounts = cfg.amounts_for(p)
    asked = questions_in(p, group, only)
    questions_block = "\n".join(
        f"{i}. {_ask_text(q, p, amounts)}" for i, q in enumerate(asked, start=1)
    )
    return template.format(
        first_name=p.first_name,
        age=int(p.age),
        work_text=WORK_TEXT[p.income_type],
        salary_dkk=p.salary_dkk,
        monthly_spending_dkk=p.monthly_spending_dkk,
        household_text=_household_text(p),
        liquid_savings_dkk=p.liquid_savings_dkk,
        investments_text=_investments_text(p),
        home_text=_home_text(p),
        debt_text=_debt_text(p),
        cover_text=_cover_text(p),
        risk_text=_risk_text(p),
        questions_block=questions_block,
    )
