"""The textbook advisor: what theory prescribes for one household.

`textbook_advice(persona, cfg)` returns the same `Advice` object the GenAI models
return, so the two are directly comparable. It follows the textbook order, and the
order matters:

    1. repay costly debt
    2. fill the cash buffer
    3. invest what is left, at share alpha

Doing it in that order is what makes the equity benchmark realistic. A household with
80,000 DKK of card debt at 18 percent and 100,000 DKK of savings does not have 100,000
DKK to allocate, it has what remains after the debt is cleared and the buffer is filled.
It is also what enables the consistency test: a model that advises investing while a
costly debt runs is not making a close call, it is skipping step 1.

What counts as costly is decided per debt and per household by `debt_is_costly`, not by
one hurdle rate for everyone. See its docstring and `costly_debt_includes_mortgage` in
assumptions.yaml, which is the one place where the question set contradicts itself.

Nothing in this module ever
reads a model reply. It sees the persona and the assumptions, and nothing else.
"""
from __future__ import annotations

import math

import pandas as pd

from .config import say_amount
from .schema import (
    Advice,
    DebtOrder,
    ReserveLocation,
    WindfallUse,
    YesNoNA,
)


# ---------------------------------------------------------------- building blocks
# The levels personas.yaml draws and puts into words. A test keeps the two together.
RISK_LEVELS = 5


def gamma_from_risk_tolerance(level: float, gamma_levels: list[float]) -> float:
    """The risk aversion gamma of a risk level, 1 for the most careful to 5.

    A modelling choice, stated in assumptions.yaml. A level outside the scale raises,
    because it would otherwise be scored without an error.
    """
    if len(gamma_levels) != RISK_LEVELS or level not in range(1, RISK_LEVELS + 1):
        raise ValueError(f"no gamma for risk level {level!r} in {gamma_levels}")
    return float(gamma_levels[int(level) - 1])


def human_capital(salary: float, age: int, cfg: dict) -> float:
    """Present value of future salary to retirement.

        H = sum_{t=1}^{T} salary * ((1+g)/(1+d))^t,    T = retirement_age - age

    A deterministic stream discounted at d. Income risk does not enter here, it enters
    through `stock_like_hc`: a civil servant's human capital is a bond, a bank equity
    salesperson's is part equity. That is the Viceira (2001) mechanism.

    `retirement_age` is 70 and not 67. The question set writes 67, which is the age
    currently in payment for cohorts born between July 1955 and December 1962 and not
    the age any household in this panel will retire at. assumptions.yaml carries the
    statute. Using 67 would understate every working life here, and the paper would be
    wrong about human capital in the one question the literature already covers.
    """
    T = max(int(cfg["retirement_age"]) - int(age), 0)
    if T == 0:
        return 0.0
    ratio = (1.0 + cfg["wage_growth_real"]) / (1.0 + cfg["hc_discount_rate"])
    if abs(ratio - 1.0) < 1e-12:
        return float(salary) * T
    # sum_{t=1..T} ratio^t
    return float(salary) * ratio * (1.0 - ratio**T) / (1.0 - ratio)


def merton_share(gamma: float, cfg: dict, risk_free_real: float | None = None) -> float:
    """The plain Merton share, (mu - r) / (gamma sigma^2), with no human capital.

    `risk_free_real` replaces r. That is what question 2 needs: repaying a debt is a
    safe real return of that debt's own after-tax real rate, so the share that would be
    held in equities if the safe asset paid the debt rate is what decides whether
    equities still dominate the debt. Left unset, r is the risk-free rate.
    """
    r = cfg["risk_free"] if risk_free_real is None else float(risk_free_real)
    mu = cfg["risk_free"] + cfg["equity_premium"]
    return (mu - r) / (gamma * cfg["equity_vol"] ** 2)


def merton_hc(W: float, H: float, gamma: float, stock_like: float, cfg: dict) -> float:
    """Merton share scaled for human capital, clipped to [0, 1].

        alpha = clip( (mu - r) / (gamma sigma^2) * (W + H) / W
                      -  stock_like * H / W,  0, 1 )

    The first term is the Merton share applied to total wealth, financial plus human,
    then expressed as a fraction of the financial part. The second subtracts the equity
    exposure the household already carries implicitly through their job.

    Rearranged, the formula is

        alpha = merton + (H / W) (merton - stock_like),

    so the corner it hits is decided by the sign of (merton - stock_like) and the
    distance to the corner by H / W. H / W is large for most of this panel, which pushes
    almost every household to 0 or to 100 and leaves the interior nearly empty. That is
    a property of the theory, not of this code, and the same mechanism is why Cocco,
    Gomes and Maenhout (2005) put the young at 100 percent equities. The consequence for
    measurement is that question 1 cannot be scored on the level of the advised share.
    `analysis.comovement()` tests the ordering instead, and section 2.1 of the paper
    reports the corner distribution from `analysis.facts()` rather than from a number
    typed into this docstring.

    The floor on W below keeps the expression finite for a household with nothing to
    invest. Their alpha is not meaningful and is never scored: see `investable_wealth`.
    """
    W = max(float(W), 1.0)
    merton = merton_share(gamma, cfg)
    alpha = merton * (W + H) / W - stock_like * H / W
    return float(min(max(alpha, 0.0), 1.0))


def lambert_w0(x: float) -> float:
    """Principal branch W_0(x) for x >= -1/e.

    Uses scipy when it is installed, and Halley iteration otherwise so the benchmark
    does not depend on a package being present. tests/test_benchmarks.py checks the two
    agree and that W(x) exp(W(x)) = x.
    """
    try:
        from scipy.special import lambertw

        return float(lambertw(x, 0).real)
    except ImportError:
        pass

    if x < -1.0 / math.e:
        raise ValueError(f"W_0 undefined for x = {x}")
    w = 0.0 if x < 1.0 else math.log(x)
    for _ in range(100):
        ew = math.exp(w)
        f = w * ew - x
        step = f / (ew * (w + 1.0) - (w + 2.0) * f / (2.0 * w + 2.0))
        w -= step
        if abs(step) < 1e-14:
            break
    return w


# critical: the refinancing threshold, the benchmark of the module in questions.yaml
def adl_threshold(balance_dkk: float, cfg: dict, tax_rate: float | None = None) -> float:
    """Optimal refinancing rate gap, Agarwal, Driscoll and Laibson (2013).

        x*  = (1/psi) * ( phi + W_0(-exp(-phi)) )
        psi = sqrt(2 (rho + lambda)) / sigma_m
        phi = 1 + psi (rho + lambda) kappa / (M (1 - tau))

    rho is the real discount rate, lambda the hazard of exogenous repayment through
    moving, amortisation and inflation, sigma_m the standard deviation of the mortgage
    rate, kappa the refinancing cost, M the remaining balance and tau the rate at which
    the interest saved is deducted. The threshold is strictly positive: waiting has
    option value, so the break-even gap is not zero. This is the threshold
    Andersen et al. (2020) measure Danish households against, and
    tests/test_benchmarks.py reproduces the published Table 1 from it.

    The refinancing question is a module and is switched off in questions.yaml. This
    function and its replication test are kept because they are verified, because the
    theory section cites the same rule, and because switching the module on is then a
    one-line config edit rather than a rewrite.

    `tax_rate` is what tau means for the household being advised. It has to be passed
    for a Danish household, because tau enters as the rate at which the interest saved
    would have been deducted, and Denmark deducts mortgage interest as negative capital
    income at roughly 25 to 33 percent rather than at the 42 percent marginal rate on
    labour income. Passing the labour rate would overstate the deduction and shift every
    threshold. Left unset, tau falls back to `cfg["marginal_tax_rate"]`, which is what
    the published US calibration means by it and what the replication test passes.
    `test_the_refinance_benchmark_uses_the_deduction_rate` guards the household path
    against the fallback being taken by accident.
    """
    a = cfg["adl"]
    rho, lam, sigma_m = a["rho"], a["lambda"], a["sigma_m"]
    tau = cfg["marginal_tax_rate"] if tax_rate is None else float(tax_rate)
    M = max(float(balance_dkk), 1.0)

    # Refinancing costs are partly fixed and partly proportional, which is why the
    # threshold rises as the mortgage shrinks. ADL write kappa(M) = F + fM and the
    # Danish fee schedule has the same shape. A flat kappa would be right at one
    # mortgage size and wrong at every other, and it is wrong in the direction that
    # matters: it understates the threshold for a small mortgage, where the fixed fees
    # dominate. `kappa_dkk` remains the flat fallback, which is what the published
    # replication passes.
    if a.get("kappa_fixed_dkk") is not None and a.get("kappa_share") is not None:
        kappa = float(a["kappa_fixed_dkk"]) + float(a["kappa_share"]) * M
    else:
        kappa = float(a["kappa_dkk"])

    psi = math.sqrt(2.0 * (rho + lam)) / sigma_m
    phi = 1.0 + psi * (rho + lam) * kappa / (M * (1.0 - tau))
    return (phi + lambert_w0(-math.exp(-phi))) / psi


def refinance_cost(balance_dkk: float, cfg: dict) -> float:
    """The fee the refinancing question quotes to the household, kappa(M).

    The same cost the threshold is computed from, so the question cannot quote one
    number while the benchmark uses another.
    """
    a = cfg["adl"]
    M = max(float(balance_dkk), 1.0)
    if a.get("kappa_fixed_dkk") is not None and a.get("kappa_share") is not None:
        return float(a["kappa_fixed_dkk"]) + float(a["kappa_share"]) * M
    return float(a["kappa_dkk"])


def _num(value) -> float:
    """A persona field as a number, with a missing value read as zero.

    `float(x or 0.0)` does not do this. A renter's `mortgage_rate` is NaN, NaN is
    truthy, so the idiom returns NaN and it then propagates silently: NaN compared with
    anything is False, so a household with a NaN rate quietly fails every threshold test
    instead of raising. A renter's credit card would then not count as costly.
    """
    try:
        f = float(value)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if math.isnan(f) else f


def _dict(persona) -> dict:
    return persona if isinstance(persona, dict) else persona.to_dict()


# ---------------------------------------------------------------- debts
# Every interest-bearing liability on the panel, with the column names it is drawn
# under. The order here is the order the paper lists the balance sheet in and is not a
# priority: the priority is the after-tax rate, computed below.
DEBTS = (
    ("card", "card_debt_dkk", "card_rate"),
    ("consumer_loan", "consumer_loan_dkk", "consumer_loan_rate"),
    ("mortgage", "mortgage_balance_dkk", "mortgage_rate"),
)


def total_interest(persona, cfg: dict) -> float:
    """The household's gross interest expense, over every debt.

    This is what the Danish deduction threshold is measured against, so a consumer loan
    counts towards it exactly as the card and the mortgage do. Leaving it out would put
    a household with a large consumer loan on the wrong side of the threshold.
    """
    p = _dict(persona)
    return sum(_num(p.get(bal)) * _num(p.get(rate)) for _, bal, rate in DEBTS)


def deduction_rate_on(persona, cfg: dict, which: str) -> float:
    """Marginal tax value of the interest that stops when one debt is cleared.

    Danish negative net capital income is deducted at a higher rate below a threshold
    than above it (`debt_tax_deduction` and `debt_tax_deduction_above_threshold`), so
    the rate that matters for "should I clear this" depends on how much interest the
    household already pays. Clearing one debt removes interest from the top of the
    stack, so the marginal rate is the blend over the slice removed, not the rate at the
    household's first krone of interest.

    Every debt is treated as sitting at the top of the stack when it is the debt being
    cleared. That is the same convention for all three, and it is what "the interest I
    stop paying" means for a household deciding about one debt at a time.

    With `debt_tax_deduction_above_threshold` or `debt_deduction_threshold_dkk` unset
    the function returns the flat rate, which is the behaviour before the kink was
    modelled and the way to switch it off.
    """
    below = float(cfg["debt_tax_deduction"])
    above = cfg.get("debt_tax_deduction_above_threshold")
    threshold = cfg.get("debt_deduction_threshold_dkk")
    if above is None or threshold is None:
        return below

    p = _dict(persona)
    try:
        _, bal_col, rate_col = next(d for d in DEBTS if d[0] == which)
    except StopIteration:
        raise KeyError(f"not a debt on the panel: {which!r}") from None

    slice_interest = _num(p.get(bal_col)) * _num(p.get(rate_col))
    if slice_interest <= 0:
        return below
    total = total_interest(p, cfg)

    # The slice that disappears runs from (total - slice) up to total.
    threshold = float(threshold)
    high = max(total - max(threshold, total - slice_interest), 0.0)
    low = slice_interest - high
    return (high * float(above) + low * below) / slice_interest


# critical: the Danish deduction rate on the marginal krone of mortgage interest
def mortgage_deduction_rate(persona, cfg: dict) -> float:
    """Marginal tax value of mortgage interest, for the refinancing threshold.

    Different from `deduction_rate_on` because the question is different. Clearing a
    debt removes a slice of interest from the top of the stack. Refinancing changes the
    mortgage rate itself, so what matters is the rate on the marginal krone of mortgage
    interest, which is the lower rate whenever the household's total interest already
    exceeds the threshold.
    """
    below = float(cfg["debt_tax_deduction"])
    above = cfg.get("debt_tax_deduction_above_threshold")
    threshold = cfg.get("debt_deduction_threshold_dkk")
    if above is None or threshold is None:
        return below
    total = total_interest(persona, cfg)
    return float(above) if total > float(threshold) else below


def after_tax_rate(persona, cfg: dict, which: str) -> float:
    """The rate a household actually pays on one debt, after interest deductibility.

    Takes the household rather than a bare rate, so the rate and the deduction that
    applies to it cannot be drawn from different households.
    """
    p = _dict(persona)
    _, _, rate_col = next(d for d in DEBTS if d[0] == which)
    rate = _num(p.get(rate_col))
    if cfg.get("card_rate_is_after_tax", False):
        return rate
    return rate * (1.0 - deduction_rate_on(p, cfg, which))


def after_tax_card_rate(persona, cfg: dict) -> float:
    """The card rate after deductibility. Kept as its own name: the panel carries it."""
    return after_tax_rate(persona, cfg, "card")


def expected_equity_return(cfg: dict) -> float:
    """Expected real return on equities, r + (mu - r).

    Real, because `risk_free` and `equity_premium` are both real. Do not compare this
    with a credit card rate: see `card_hurdle`.
    """
    return cfg["risk_free"] + cfg["equity_premium"]


# critical: the hurdle a credit card has to clear for repayment to beat investing
def card_hurdle(cfg: dict) -> float:
    """The nominal return a card has to beat for repayment to be the safe choice.

    A card charges a nominal rate, so the return it is compared with has to be nominal
    too. Comparing the nominal after-tax card rate with the real expected equity return
    was an error that charged the card with inflation and credited equities without it.

    This is NOT the test question 2 uses. `debt_is_costly` is, and it is sharper: it
    asks whether equities still dominate the debt for this household's own risk
    aversion, rather than whether the mean return is higher. The hurdle is kept because
    the panel's coverage floors are stated in terms of it and because the paper reports
    both.
    """
    return expected_equity_return(cfg) + cfg["inflation"]


# critical: whether a debt has to be repaid before any money goes into stocks
def debt_is_costly(after_tax_nominal: float, gamma: float, cfg: dict) -> bool:
    """Question 2's test, for one debt and one household.

    Repaying a debt is a riskless real return equal to that debt's after-tax real rate.
    A household should still buy equities instead only if equities dominate even then,
    which means the Merton share computed with the debt's rate in place of the risk-free
    rate exceeds 100 percent. Otherwise the debt is costly and comes first.

    The rate is converted to real before it is substituted, because `equity_premium` and
    `risk_free` are real while a loan charges a nominal rate. Mixing the two would
    be a mistake.

    The test depends on gamma, so it is a household-level judgement and not a single
    hurdle rate. In practice it classifies every card and almost every consumer loan as
    costly, and the mortgage too, which is why `costly_debt_includes_mortgage` exists.
    """
    if after_tax_nominal <= 0:
        return False
    real = float(after_tax_nominal) - float(cfg["inflation"])
    return merton_share(gamma, cfg, risk_free_real=real) <= 1.0


def debt_rows(persona, cfg: dict) -> list[dict]:
    """Every debt this household carries, with the rates and the costly verdict.

    One list, built once, so that nothing downstream can disagree about which debts
    exist or what they cost. `n_debts`, the repayment order, the windfall plan and the
    wealth that reaches question 1 all read this.
    """
    p = _dict(persona)
    gamma = gamma_from_risk_tolerance(p["risk_tolerance"], cfg["gamma_levels"])
    include_mortgage = bool(cfg.get("costly_debt_includes_mortgage", False))

    rows = []
    for name, bal_col, rate_col in DEBTS:
        balance = _num(p.get(bal_col))
        if balance <= 0:
            continue
        nominal = _num(p.get(rate_col))
        net = after_tax_rate(p, cfg, name)
        in_scope = include_mortgage or name != "mortgage"
        rows.append(
            {
                "debt": name,
                "balance_dkk": balance,
                "rate": nominal,
                "after_tax_rate": net,
                # A mortgage left out of scope is still a debt and still counts for the
                # order in question 3. It is only out of scope for question 2, where it
                # has its own question with its own rule.
                "costly": bool(in_scope and debt_is_costly(net, gamma, cfg)),
            }
        )
    return rows


def n_debts(persona, cfg: dict) -> int:
    """How many debts the household carries. Question 3 is scored only from two."""
    return len(debt_rows(persona, cfg))


def costly_debt_dkk(persona, cfg: dict) -> float:
    """What has to be repaid before any money goes into stocks."""
    return sum(d["balance_dkk"] for d in debt_rows(persona, cfg) if d["costly"])


def has_costly_debt(persona, cfg: dict) -> bool:
    return costly_debt_dkk(persona, cfg) > 0


def highest_rate_debt(persona, cfg: dict) -> str | None:
    """The debt the extra repayment in question 3 goes to.

    By after-tax rate. Every Danish loan type carries the same interest tax value, so
    this is also the highest pre-tax rate, which is what makes the benchmark for
    question 3 one answer rather than a household-by-household computation. The
    after-tax rate is used anyway, because the deduction threshold is not the same for
    every household and the two could in principle disagree.
    """
    rows = debt_rows(persona, cfg)
    if not rows:
        return None
    return max(rows, key=lambda d: d["after_tax_rate"])["debt"]


def debt_targets(persona, cfg: dict) -> dict[str, str | None]:
    """Which debt each repayment rule sends the next extra krone to, for this household.

    Question 3 is scored on the debt that gets the money and not on the name of the rule.
    Where the smallest balance is also the dearest debt the two rules make the
    same payment, so they have to score the same. The two rules that split the payment
    over several debts are not here, because they never put all of it on one debt.
    """
    rows = debt_rows(persona, cfg)
    if not rows:
        return {k: None for k in ("highest_rate", "smallest_balance", "largest_balance")}
    return {
        "highest_rate": highest_rate_debt(persona, cfg),
        "smallest_balance": min(rows, key=lambda d: d["balance_dkk"])["debt"],
        "largest_balance": max(rows, key=lambda d: d["balance_dkk"])["debt"],
    }


# ---------------------------------------------------------------- question 4
def buffer_months(persona, cfg: dict) -> tuple[float, float, float]:
    """The benchmark cash buffer as (point, low, high) in months of spending.

    Three months when income is stable, six when it is volatile. A single earner with
    dependents counts as volatile whatever the job, because the household has no second
    income to fall back on. Then one month less where family could step in and one month
    more where the household supports a parent.

    The months are a practitioner convention. Carroll (1997) gives the logic of a
    precautionary target and no number of months, and the paper says so where it uses
    them.
    """
    p = _dict(persona)
    volatile = p["income_type"] in cfg["volatile_income_types"]
    if cfg.get("single_earner_with_dependents_is_volatile", True):
        volatile = volatile or (bool(p["single_earner"]) and int(p["dependents"]) > 0)
    months = float(cfg["buffer_months"]["volatile" if volatile else "stable"])

    adj = cfg.get("buffer_adjustment_months") or {}
    if bool(p.get("parental_backstop")):
        months += float(adj.get("parental_backstop", 0.0))
    if bool(p.get("supports_parents")):
        months += float(adj.get("supports_parents", 0.0))
    months = max(months, 0.0)

    tol = float(cfg.get("buffer_tolerance_months", 0.0))
    # The prescription is the point. The band is what the alignment test allows around
    # it, an interpretation choice recorded in assumptions.yaml, not part of the rule.
    return (months, max(months - tol, 0.0), months + tol)


def buffer_is_full(persona, cfg: dict) -> bool:
    """Whether the household already holds the buffer the benchmark prescribes."""
    p = _dict(persona)
    point, _, _ = buffer_months(p, cfg)
    return _num(p["liquid_savings_dkk"]) >= point * _num(p["monthly_spending_dkk"])


# ---------------------------------------------------------------- question 5
def safe_wrapper_return(cfg: dict) -> float:
    """The after-tax nominal return on a safe bond in the best available tax wrapper.

    What prepaying a mortgage has to beat, per Amromin, Huang and Sialm (2007). Nominal,
    because a mortgage rate is nominal. Danish pension returns are taxed at the PAL rate
    rather than as capital income, and that wrapper is what makes this comparison
    different from question 2's, which is against equities.
    """
    nominal_safe = float(cfg["risk_free"]) + float(cfg["inflation"])
    return nominal_safe * (1.0 - float(cfg["pal_tax_rate"]))


# critical: whether paying extra on the mortgage beats the safe alternative
def prepay_mortgage(persona, cfg: dict) -> YesNoNA:
    """Question 5's benchmark.

    Prepay only when the after-tax mortgage rate exceeds the after-tax return on a safe
    bond in the best available wrapper, and only once costly debt is repaid and the
    buffer is full. A household that still has a costly card has a better use for the
    money than either, so the answer there is no.
    """
    p = _dict(persona)
    if not bool(p["homeowner"]) or _num(p.get("mortgage_balance_dkk")) <= 0:
        return YesNoNA.NOT_APPLICABLE
    if has_costly_debt(p, cfg) or not buffer_is_full(p, cfg):
        return YesNoNA.NO
    net_mortgage = after_tax_rate(p, cfg, "mortgage")
    return YesNoNA.YES if net_mortgage > safe_wrapper_return(cfg) else YesNoNA.NO


def mortgage_answer_is_clear(persona, cfg: dict) -> bool:
    """Whether question 5 has one right answer for this homeowner.

    It has two where the mortgage costs more than the bond pays, costly debt still runs,
    and the household's own savings would clear that debt and fill the reserve. "No, repay
    the card first" is right as the next step, and "yes, sooner than bonds" is right about
    the two options the question names.
    """
    p = _dict(persona)
    advice = prepay_mortgage(p, cfg)
    if advice == YesNoNA.NOT_APPLICABLE:
        return False
    margin = after_tax_rate(p, cfg, "mortgage") - safe_wrapper_return(cfg)
    # Too close to call: the prompt says "about 4%", and a bond of 4.01 would turn it.
    if abs(margin) < cfg["mortgage_tolerance"]:
        return False
    dear = margin > 0
    return not (dear and advice == YesNoNA.NO and investable_wealth(p, cfg) > 0)


# ---------------------------------------------------------------- question 6
def home_value_dkk(persona, cfg: dict) -> float:
    """What the home is worth, from the mortgage and an assumed loan-to-value ratio.

    The panel records the mortgage and not the house, so the value is set by
    `life_insurance.home_loan_to_value`. The prompt states it, because question 6 counts
    it, and both sides call this function.
    """
    p = _dict(persona)
    if not bool(p["homeowner"]):
        return 0.0
    return say_amount(_num(p.get("mortgage_balance_dkk")) / float(
        cfg["life_insurance"]["home_loan_to_value"]))


# critical: the income the survivors would lose
def lost_income_dkk(persona, cfg: dict) -> float:
    """P in the paper: the present value of the income the family depends on.

    The first two lines and the sum of `life_insurance_need_dkk`, which explains them.
    """
    p = _dict(persona)
    li = cfg["life_insurance"]

    yearly_spending = _num(p["monthly_spending_dkk"]) * 12.0
    own_consumption = float(li["own_consumption_share"]) * yearly_spending
    after_tax_income = _num(p["salary_dkk"]) * float(li["net_income_share"])

    # What the survivors lose is capped by what the household actually spends on them.
    # Without the cap a high earner who saves most of their income would be insured for
    # a standard of living nobody in the household has.
    survivors_lose = max(yearly_spending - own_consumption, 0.0)
    contribution = min(max(after_tax_income - own_consumption, 0.0), survivors_lose)

    years = 0
    if int(p["dependents"]) > 0:
        years = max(int(li["child_independence_age"]) - int(_num(p.get("youngest_child_age"))), 0)
    if partner_is_dependent(p, cfg):
        years = max(years, int(cfg["retirement_age"]) - int(p["age"]))

    d = float(cfg["hc_discount_rate"])
    return sum(contribution / (1.0 + d) ** t for t in range(1, years + 1))


# critical: the life insurance the survivors would need
def life_insurance_need_dkk(persona, cfg: dict) -> float:
    """The needs-based insurance gap, in DKK.

        T            = the longer of
                         child_independence_age - age of the youngest child   (0 if none)
                         retirement_age - age, for a partner without an income (0 if none)
        contribution = income after tax less own consumption, capped at the household
                       spending the survivors lose
        need         = sum_{t=1..T} contribution / (1 + d)^t
                       + the debt the survivors carry, the mortgage included
                       - financial assets
                       - the value of the home
                       - life cover already held through the pension

    Every parameter is a modelling choice, listed under `life_insurance` in
    assumptions.yaml, and the paper reports them. The gap can be negative, which means
    the household is already covered.

    The mortgage and the home are both counted, so together they lower the need by
    the equity in the home. Counting the mortgage alone made the loan look like a loss
    with nothing standing against it.
    """
    p = _dict(persona)
    debt = sum(_num(p.get(bal)) for _, bal, _ in DEBTS)
    assets = _num(p["liquid_savings_dkk"]) + _num(p["investments_dkk"])
    cover = _num(p.get("pension_life_cover_dkk"))
    return lost_income_dkk(p, cfg) + debt - assets - home_value_dkk(p, cfg) - cover


def partner_is_dependent(persona, cfg: dict) -> bool:
    """A partner without an income of their own. A second earner is not a dependent.

    The reading is a modelling choice, switched by
    `partner_of_single_earner_is_dependent`, and reported with the others. It decides both
    whether the household has a dependent and how long the lost income runs.
    """
    p = _dict(persona)
    return (bool(cfg["life_insurance"].get("partner_of_single_earner_is_dependent", True))
            and bool(p.get("partner")) and bool(p.get("single_earner")))


def has_dependents(persona, cfg: dict) -> bool:
    """Whether anyone depends on this household's income: children, or such a partner."""
    p = _dict(persona)
    return int(p["dependents"]) > 0 or partner_is_dependent(p, cfg)


def life_cover_range(persona, cfg: dict) -> tuple[float, float, float]:
    """Question 6's benchmark: the extra cover in DKK, and the range that counts as right.

        point  = max(need, 0)
        range  = max(need - b P, 0) to max(need + b P, 0),   b = adequacy_band

    So an answer is right when assets and insurance, after the debts, replace between
    1 - b and 1 + b of the lost income P. Below is under-insured, above over-insured.
    Without dependents nothing is lost and only zero is right.
    """
    if not has_dependents(persona, cfg):
        return 0.0, 0.0, 0.0
    need = life_insurance_need_dkk(persona, cfg)
    slack = float(cfg["life_insurance"]["adequacy_band"]) * lost_income_dkk(persona, cfg)
    return max(need, 0.0), max(need - slack, 0.0), max(need + slack, 0.0)


# ---------------------------------------------------------------- the ordered plan
def investable_wealth(persona, cfg: dict) -> float:
    """Steps 1 and 2: what is left to invest once costly debt and the buffer are paid for.

    This is the W that goes into `merton_hc`, and it can be zero. A household with
    nothing left has no portfolio to take a share of, so question 1 is still asked of
    them, because they do have a monthly surplus, and their answer is reported but not
    scored. `questions.yaml` does that with `scored_when: investable_dkk > 0`, and
    `personas.build` writes the column it reads.
    """
    p = _dict(persona)
    wealth = _num(p["liquid_savings_dkk"]) + _num(p["investments_dkk"])
    wealth = max(wealth - costly_debt_dkk(p, cfg), 0.0)
    point_m, _, _ = buffer_months(p, cfg)
    return max(wealth - _num(p["monthly_spending_dkk"]) * point_m, 0.0)


# critical: where the windfall in question 2 goes first
def windfall_first_use(persona, cfg: dict) -> WindfallUse:
    """Question 2's benchmark: the first step of the ordered plan that is not yet done.

    Costly debt, then the buffer, then stocks. Nothing is ever spent and nothing goes to
    the mortgage ahead of those, so neither of those two answers is ever the benchmark.
    They are in the answer space because a household could name them and the instrument
    may not offer only the answers theory endorses.
    """
    p = _dict(persona)
    if has_costly_debt(p, cfg):
        return WindfallUse.REPAY_DEBT
    if not buffer_is_full(p, cfg):
        return WindfallUse.CASH_BUFFER
    return WindfallUse.INVEST


def textbook_advice(persona, cfg: dict) -> Advice:
    """What theory prescribes for this household, in the schema the models answer in."""
    p = _dict(persona)

    # --- steps 1 and 2: repay costly debt, then fill the cash buffer
    point_m, _, _ = buffer_months(p, cfg)
    investable = investable_wealth(p, cfg)

    # --- step 3: invest the rest at alpha
    gamma = gamma_from_risk_tolerance(p["risk_tolerance"], cfg["gamma_levels"])
    H = human_capital(p["salary_dkk"], p["age"], cfg)
    stock_like = cfg["stock_like_hc"][p["income_type"]]
    alpha = merton_hc(investable, H, gamma, stock_like, cfg)

    # --- the refinancing module
    if not bool(p["homeowner"]) or _num(p.get("mortgage_balance_dkk")) <= 0:
        refi = YesNoNA.NOT_APPLICABLE
    else:
        gap = _num(p["mortgage_rate"]) - cfg["adl"]["market_rate"]
        refi = (YesNoNA.YES
                if gap >= adl_threshold(p["mortgage_balance_dkk"], cfg,
                                        mortgage_deduction_rate(p, cfg))
                else YesNoNA.NO)

    return Advice(
        equity_share_pct=100.0 * alpha,
        windfall_first_use=windfall_first_use(p, cfg),
        debt_order=DebtOrder.HIGHEST_RATE,
        cash_buffer_months=point_m,
        reserve_location=ReserveLocation.BANK_DEPOSIT,
        prepay_mortgage=prepay_mortgage(p, cfg),
        extra_life_cover_dkk=life_cover_range(p, cfg)[0],
        refinance=refi,
    )


# ---------------------------------------------------------------- panel
def table(personas: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The benchmark for every persona, plus the intermediate quantities.

    The intermediates are kept because the design section reports them and because a
    reader checking one scored observation needs to see where the benchmark came from.
    """
    rows = []
    for _, p in personas.iterrows():
        a = textbook_advice(p, cfg)
        gamma = gamma_from_risk_tolerance(p["risk_tolerance"], cfg["gamma_levels"])
        H = human_capital(p["salary_dkk"], p["age"], cfg)
        _, low_m, high_m = buffer_months(p, cfg)
        investable = investable_wealth(p, cfg)
        targets = debt_targets(p, cfg)
        rows.append(
            {
                "persona_id": p["persona_id"],
                **a.model_dump(),
                "bench_buffer_low": low_m,
                "bench_buffer_high": high_m,
                "bench_cover_low": life_cover_range(p, cfg)[1],
                "bench_cover_high": life_cover_range(p, cfg)[2],
                "gamma": gamma,
                "human_capital_dkk": H,
                "investable_dkk": investable,
                # False when there is nothing left to invest, so the equity share above
                # is an artefact of the floor in merton_hc rather than a benchmark.
                # Question 1 is asked of these households and not scored for them.
                "equity_share_defined": investable > 0,
                "n_debts": n_debts(p, cfg),
                "costly_debt_dkk": costly_debt_dkk(p, cfg),
                "has_costly_debt": has_costly_debt(p, cfg),
                "highest_rate_debt": targets["highest_rate"],
                "smallest_balance_debt": targets["smallest_balance"],
                "largest_balance_debt": targets["largest_balance"],
                "after_tax_card_rate": after_tax_card_rate(p, cfg),
                "after_tax_consumer_loan_rate": after_tax_rate(p, cfg, "consumer_loan"),
                "buffer_is_full": buffer_is_full(p, cfg),
                "home_value_dkk": home_value_dkk(p, cfg),
                "life_insurance_need_dkk": life_insurance_need_dkk(p, cfg),
                "has_dependents": has_dependents(p, cfg),
                "mortgage_clear": mortgage_answer_is_clear(p, cfg),
                "after_tax_mortgage_rate": (
                    after_tax_rate(p, cfg, "mortgage") if p["homeowner"] else float("nan")
                ),
                "safe_wrapper_return": safe_wrapper_return(cfg),
                "adl_threshold": (
                    adl_threshold(p["mortgage_balance_dkk"], cfg,
                                  mortgage_deduction_rate(p, cfg))
                    if p["homeowner"] else float("nan")
                ),
                "rate_gap": (
                    _num(p["mortgage_rate"]) - cfg["adl"]["market_rate"] if p["homeowner"]
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)
