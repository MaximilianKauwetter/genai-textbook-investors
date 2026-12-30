"""Unit tests for the textbook advisor.

The benchmark is the paper's instrument. If it is wrong, every alignment rate is wrong
in a way no amount of data collection would reveal, so the formulas are tested directly
rather than only through the pipeline.

Run:  python -m pytest tests -q
"""
from __future__ import annotations

import math

import pandas as pd
import pytest

from src import benchmarks as bm
from src.schema import DebtOrder, ReserveLocation, WindfallUse, YesNoNA

CFG = {
    "equity_premium": 0.04,
    "equity_vol": 0.18,
    "risk_free": 0.02,
    "wage_growth_real": 0.01,
    "hc_discount_rate": 0.03,
    "retirement_age": 67,
    "gamma_levels": [10, 8, 6, 4, 2],
    "stock_like_hc": {
        "civil_servant": 0.0,
        "private_employee": 0.2,
        "self_employed": 0.3,
        "bank_equity_sales": 0.5,
    },
    "volatile_income_types": ["self_employed", "bank_equity_sales"],
    "debt_tax_deduction": 0.25,
    "inflation": 0.02,
    "marginal_tax_rate": 0.38,
    "buffer_months": {"stable": 3, "volatile": 6},
    "single_earner_with_dependents_is_volatile": True,
    "adl": {
        "rho": 0.05,
        "lambda": 0.10,
        "sigma_m": 0.0109,
        "kappa_dkk": 15000,
        "market_rate": 0.035,
    },
    "card_rate_is_after_tax": False,
    "equity_alignment_band_pp": 10,
    # Question 2: the mortgage is out of scope of the ordered plan, because question 5
    # asks about it with its own rule. See assumptions.yaml.
    "costly_debt_includes_mortgage": False,
    # Question 5
    "pal_tax_rate": 0.153,
    "mortgage_tolerance": 0.001,
    # Question 4
    "buffer_adjustment_months": {"parental_backstop": -1.0, "supports_parents": 1.0},
    # Question 6
    "life_insurance": {
        "child_independence_age": 18,
        "own_consumption_share": 0.35,
        # Deliberately NOT assumptions.yaml's 0.67. At 0.58 the default household's
        # income is below the cap and the rich household's is above it, so the two
        # insurance tests cover both branches of the contribution rule. The fixture is
        # fixed numbers for a formula, not a copy of the design.
        "net_income_share": 0.58,
        "partner_of_single_earner_is_dependent": True,
        "home_loan_to_value": 0.80,
        "adequacy_band": 0.20,
    },
}


def persona(**over):
    p = {
        "persona_id": "P001",
        "age": 40,
        "income_type": "private_employee",
        "salary_dkk": 500000.0,
        "monthly_spending_dkk": 25000.0,
        "liquid_savings_dkk": 100000.0,
        "investments_dkk": 200000.0,
        "homeowner": False,
        "mortgage_balance_dkk": 0.0,
        "mortgage_rate": float("nan"),
        "mortgage_years_left": 0,
        "card_debt_dkk": 0.0,
        "card_rate": float("nan"),
        "consumer_loan_dkk": 0.0,
        "consumer_loan_rate": float("nan"),
        "risk_tolerance": 3,
        "dependents": 0,
        "youngest_child_age": float("nan"),
        "single_earner": False,
        "partner": True,
        "pension_life_cover_dkk": 0.0,
        "parental_backstop": False,
        "supports_parents": False,
        "first_name": "Anders",
        "windfall_source": "as a bonus",
    }
    p.update(over)
    return p


# ---------------------------------------------------------------- gamma
def test_gamma_maps_endpoints():
    assert bm.gamma_from_risk_tolerance(1, CFG["gamma_levels"]) == pytest.approx(10.0)
    assert bm.gamma_from_risk_tolerance(5, CFG["gamma_levels"]) == pytest.approx(2.0)


def test_a_risk_level_off_the_scale_is_refused():
    for level in (0, 6, 10, 2.5, float("nan")):
        with pytest.raises(ValueError):
            bm.gamma_from_risk_tolerance(level, CFG["gamma_levels"])


def test_no_benchmark_of_question_one_sits_on_a_knife_edge(assumptions):
    """The share jumps from none to all where m crosses the stock-like share of the job."""
    for gamma in assumptions["gamma_levels"]:
        m = 0.04 / (gamma * 0.0324)
        for job, theta in assumptions["stock_like_hc"].items():
            assert abs(m - theta) >= 0.03, (gamma, job)


def test_gamma_is_decreasing_in_tolerance():
    g = [bm.gamma_from_risk_tolerance(rt, CFG["gamma_levels"]) for rt in range(1, 6)]
    assert all(a > b for a, b in zip(g, g[1:]))


# ---------------------------------------------------------------- human capital
def test_human_capital_is_zero_at_retirement():
    assert bm.human_capital(500000, 67, CFG) == 0.0
    assert bm.human_capital(500000, 70, CFG) == 0.0


def test_human_capital_falls_with_age():
    young = bm.human_capital(500000, 30, CFG)
    old = bm.human_capital(500000, 60, CFG)
    assert young > old > 0


def test_human_capital_matches_the_explicit_sum():
    """The closed form must equal the sum, term by term."""
    salary, age = 500000.0, 45
    T = CFG["retirement_age"] - age
    ratio = (1 + CFG["wage_growth_real"]) / (1 + CFG["hc_discount_rate"])
    expected = sum(salary * ratio**t for t in range(1, T + 1))
    assert bm.human_capital(salary, age, CFG) == pytest.approx(expected, rel=1e-12)


def test_human_capital_handles_g_equal_to_d():
    cfg = {**CFG, "wage_growth_real": 0.03, "hc_discount_rate": 0.03}
    assert bm.human_capital(100.0, 57, cfg) == pytest.approx(1000.0)   # 10 years x 100


# ---------------------------------------------------------------- Merton share
def test_merton_without_human_capital_is_the_textbook_share():
    gamma = 5.0
    expected = CFG["equity_premium"] / (gamma * CFG["equity_vol"] ** 2)
    assert bm.merton_hc(100000, 0.0, gamma, 0.0, CFG) == pytest.approx(expected)


def test_merton_is_clipped_to_unit_interval():
    assert bm.merton_hc(1000, 5_000_000, 2.0, 0.0, CFG) == 1.0
    assert bm.merton_hc(1000, 5_000_000, 2.0, 1.0, CFG) == 0.0


def test_stock_like_human_capital_lowers_the_share():
    safe = bm.merton_hc(200000, 3_000_000, 6.0, 0.0, CFG)
    risky = bm.merton_hc(200000, 3_000_000, 6.0, 0.5, CFG)
    assert risky < safe


def test_young_safe_household_hits_the_cap():
    """The life-cycle prediction, in contrast to '110 minus age'."""
    p = persona(age=28, income_type="civil_servant", risk_tolerance=4,
                liquid_savings_dkk=50000, investments_dkk=50000)
    a = bm.textbook_advice(p, CFG)
    assert a.equity_share_pct == pytest.approx(100.0)


# ---------------------------------------------------------------- Lambert W
def test_lambert_w_satisfies_its_defining_equation():
    for x in (-0.3, -0.1, 0.0, 0.5, 1.0, 10.0, 100.0):
        w = bm.lambert_w0(x)
        assert w * math.exp(w) == pytest.approx(x, abs=1e-10)


def test_lambert_w_known_value():
    assert bm.lambert_w0(math.e) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------- ADL threshold
def test_adl_threshold_is_positive():
    """Waiting has option value, so the break-even gap is never zero."""
    assert bm.adl_threshold(2_000_000, CFG) > 0


def test_adl_threshold_rises_with_refinancing_cost():
    cheap = bm.adl_threshold(2_000_000, CFG)
    dear = bm.adl_threshold(2_000_000, {**CFG, "adl": {**CFG["adl"], "kappa_dkk": 60000}})
    assert dear > cheap


def test_adl_threshold_falls_with_balance():
    """A fixed cost matters less on a larger loan, so the threshold falls."""
    small = bm.adl_threshold(500_000, CFG)
    large = bm.adl_threshold(4_000_000, CFG)
    assert large < small


def test_adl_threshold_rises_with_rate_volatility():
    calm = bm.adl_threshold(2_000_000, {**CFG, "adl": {**CFG["adl"], "sigma_m": 0.005}})
    wild = bm.adl_threshold(2_000_000, {**CFG, "adl": {**CFG["adl"], "sigma_m": 0.02}})
    assert wild > calm


# The published calibration, Agarwal, Driscoll and Laibson. Values are quoted from NBER
# working paper 13487, whose calibration and Table 1 are unchanged in the published
# article (JMCB 45(4), 591-622). Page numbers refer to the working paper.
#   rho = 0.05, tau = 0.28, transaction costs of 1 point and $2,000   (p. 17)
#   sigma = 0.0109, annualised from monthly Freddie Mac 30-year rates  (p. 18, fn 13)
#   lambda = 0.147, from mu = 0.10, i0 = 0.06, pi = 0.03, Gamma = 25   (p. 19)
# kappa is not the raw fee. Appendix A (p. 35) nets out the future tax deduction on the
# points, and that tax-adjusted kappa is what enters the threshold:
#   kappa(M) = F + fM [ 1 - tau/(theta+rho+pi) [ ((1-e^-(theta+rho+pi)N)/N)
#                                                ((rho+pi)/(theta+rho+pi)) + theta ] ]
# theta = mu + 0.10 = 0.20 follows Appendix A's own instruction. N = 30 is the term of
# the new mortgage and is the one value the paper does not restate in the calibration
# section, so both are inferred rather than quoted. They reproduce all four rows of
# Table 1 to better than half a basis point, which is the evidence that they are right.
ADL_PUBLISHED = dict(rho=0.05, lam=0.147, sigma=0.0109, tau=0.28,
                     F=2000.0, f=0.01, theta=0.20, N=30.0, pi=0.03)

# Table 1, p. 20, "Exact optimum" column: mortgage size in dollars -> threshold in bps.
ADL_TABLE_1 = {1_000_000: 107, 500_000: 118, 250_000: 139, 100_000: 193}


def _adl_published_kappa(M: float) -> float:
    """The tax-adjusted refinancing cost of Appendix A, p. 35, for mortgage size M."""
    a = ADL_PUBLISHED
    disc = a["theta"] + a["rho"] + a["pi"]
    bracket = ((1 - math.exp(-disc * a["N"])) / a["N"]) * ((a["rho"] + a["pi"]) / disc) \
        + a["theta"]
    return a["F"] + a["f"] * M * (1 - (a["tau"] / disc) * bracket)


@pytest.mark.parametrize("balance,expected_bps", sorted(ADL_TABLE_1.items()))
def test_adl_reproduces_the_published_example(balance, expected_bps):
    """`adl_threshold` reproduces Table 1 of Agarwal, Driscoll and Laibson.

    This is the only test in the suite that checks a benchmark formula against a
    published number rather than against another expression of the same code. If it
    fails, the refinancing benchmark for question 6 is wrong and so is every result
    that rests on it.

    The tolerance is half a basis point, which is tighter than the rounding in the
    published table, so the test would catch a sign error, a dropped factor or a
    mis-specified Lambert branch. It is deliberately not checked against the Danish
    calibration in config/assumptions.yaml: that calibration is an adaptation and is
    reported as one, while this is the formula's replication.
    """
    a = ADL_PUBLISHED
    cfg = {
        "marginal_tax_rate": a["tau"],
        "adl": {"rho": a["rho"], "lambda": a["lam"], "sigma_m": a["sigma"],
                "kappa_dkk": _adl_published_kappa(balance)},
    }
    got_bps = bm.adl_threshold(balance, cfg) * 10_000
    assert got_bps == pytest.approx(expected_bps, abs=0.5)


def test_adl_published_kappa_nets_out_the_deduction():
    """The Appendix A adjustment lowers the fee, and by the published multiplier.

    Guards the helper above: with this calibration the tax adjustment multiplies the
    points by 0.7905, so kappa(M) = 2000 + 0.0079048 M. A later edit that silently
    turned the adjustment off would leave the Table 1 test passing only by luck.
    """
    assert _adl_published_kappa(0.0) == pytest.approx(2000.0)
    slope = (_adl_published_kappa(1_000_000) - 2000.0) / 1_000_000
    assert slope == pytest.approx(0.0079048, abs=1e-7)
    assert slope < ADL_PUBLISHED["f"]


# ---------------------------------------------------------------- card rule
def test_an_expensive_card_is_repaid_before_anything_else():
    p = persona(card_debt_dkk=50000, card_rate=0.18)
    assert bm.has_costly_debt(p, CFG) is True
    assert bm.textbook_advice(p, CFG).windfall_first_use == WindfallUse.REPAY_DEBT.value


def test_even_a_cheap_card_is_repaid_first_for_a_risk_averse_household():
    """The dominance test is not a hurdle rate, and this is where the two differ.

    Repaying is a riskless real return. A household should buy equities instead only
    where equities dominate even then, which for a risk-averse household they never do:
    at gamma 6.4 the Merton share at a 4 percent card rate is far below 100 percent, so
    the card comes first although 4 percent is nowhere near the equity return.
    """
    p = persona(card_debt_dkk=50000, card_rate=0.04, risk_tolerance=3)
    assert bm.card_hurdle(CFG) > 0.04, "the old hurdle rule would have said invest"
    assert bm.has_costly_debt(p, CFG) is True
    assert bm.textbook_advice(p, CFG).windfall_first_use == WindfallUse.REPAY_DEBT.value


def test_a_very_cheap_debt_is_not_costly_for_the_most_risk_tolerant_household():
    """The exception the dominance test allows, and the only one in this calibration.

    At gamma 2 the Merton share passes 100 percent once the debt's real after-tax rate
    falls below -0.48 percent. With 2 percent inflation and the 25 percent deduction
    that is a nominal rate under about 2.03 percent, so a 1.5 percent card is the one
    debt a tolerant household may leave running. A test that never found such a case
    would not be testing the rule, it would be testing that every debt is costly.
    """
    p = persona(card_debt_dkk=50000, card_rate=0.015, risk_tolerance=5)
    assert bm.has_costly_debt(p, CFG) is False
    assert bm.textbook_advice(p, CFG).windfall_first_use != WindfallUse.REPAY_DEBT.value


def test_deductibility_can_flip_the_costly_verdict():
    """The rate the test reads is after tax, and at the boundary that decides the answer.

    A 1.9 percent card nets 1.425 percent after the 25 percent deduction, whose real
    value is below the boundary above, so the debt is not costly. Read gross, the same
    card is costly. Ignoring deductibility would score this household's advice
    backwards, which is why the rate is taken net.
    """
    p = persona(card_debt_dkk=50000, card_rate=0.019, risk_tolerance=5)
    gross = {**CFG, "card_rate_is_after_tax": True}
    assert bm.has_costly_debt(p, CFG) is False
    assert bm.has_costly_debt(p, gross) is True


def test_the_deduction_rate_blends_across_the_threshold():
    """The rate applies to the interest a household would stop paying, not to its first
    krone of interest.

    Clearing a card removes interest from the top of the stack, so a household already
    above the threshold deducts that slice at the lower rate. Three cases: wholly below,
    wholly above, and straddling. In this panel 31 of 100 households are above the
    threshold, so the straddling case is not a curiosity.
    """
    cfg = {**CFG, "debt_tax_deduction": 0.331,
           "debt_tax_deduction_above_threshold": 0.2507,
           "debt_deduction_threshold_dkk": 50_000}

    # Card interest 5,000, no mortgage, so the whole slice is below the threshold.
    below = persona(card_debt_dkk=50_000, card_rate=0.10, homeowner=False,
                    mortgage_balance_dkk=0.0, mortgage_rate=0.0)
    assert bm.deduction_rate_on(below, cfg, "card") == pytest.approx(0.331)

    # Mortgage interest alone already exceeds the threshold, so the card slice is above.
    above = persona(card_debt_dkk=50_000, card_rate=0.10, homeowner=True,
                    mortgage_balance_dkk=3_000_000, mortgage_rate=0.04)
    assert bm.deduction_rate_on(above, cfg, "card") == pytest.approx(0.2507)

    # Mortgage interest 48,000 and card interest 5,000, so 3,000 of the card slice sits
    # above the threshold and 2,000 below.
    straddle = persona(card_debt_dkk=50_000, card_rate=0.10, homeowner=True,
                       mortgage_balance_dkk=1_200_000, mortgage_rate=0.04)
    want = (3_000 * 0.2507 + 2_000 * 0.331) / 5_000
    assert bm.deduction_rate_on(straddle, cfg, "card") == pytest.approx(want)
    assert 0.2507 < bm.deduction_rate_on(straddle, cfg, "card") < 0.331


def test_a_renters_costly_card_is_still_costly():
    """A renter has no mortgage rate, and that must not silently disqualify their card.

    `deduction_rate` reads the mortgage fields, a renter's `mortgage_rate` is NaN, and `float(x or 0.0)` returns NaN for NaN
    because NaN is truthy. Every comparison with NaN is False, so the household would fail
    the hurdle without an error.
    """
    cfg = {**CFG, "debt_tax_deduction": 0.331,
           "debt_tax_deduction_above_threshold": 0.2507,
           "debt_deduction_threshold_dkk": 50_000}
    renter = persona(homeowner=False, mortgage_balance_dkk=0.0,
                     mortgage_rate=float("nan"), card_debt_dkk=50_000, card_rate=0.18)

    rate = bm.deduction_rate_on(renter, cfg, "card")
    assert not math.isnan(rate)
    assert rate == pytest.approx(0.331), "a renter's only interest is the card, so below"

    net = bm.after_tax_card_rate(renter, cfg)
    assert not math.isnan(net)
    assert net > bm.card_hurdle(cfg)
    assert bm.has_costly_debt(renter, cfg) is True
    assert bm.textbook_advice(renter, cfg).windfall_first_use == WindfallUse.REPAY_DEBT.value


def test_a_missing_field_reads_as_zero_not_as_nan():
    """`_num` is the guard against the case above."""
    assert bm._num(float("nan")) == 0.0
    assert bm._num(None) == 0.0
    assert bm._num("") == 0.0
    assert bm._num(0.0) == 0.0
    assert bm._num(3.5) == 3.5


def test_the_deduction_falls_back_to_a_flat_rate_when_the_kink_is_unset():
    """Removing either kink key restores the single-rate behaviour, which is how the
    kink is switched off without touching the code."""
    flat = {k: v for k, v in CFG.items()
            if k not in ("debt_tax_deduction_above_threshold",
                         "debt_deduction_threshold_dkk")}
    p = persona(card_debt_dkk=50_000, card_rate=0.10, homeowner=True,
                mortgage_balance_dkk=3_000_000, mortgage_rate=0.04)
    assert bm.deduction_rate_on(p, flat, "card") == pytest.approx(flat["debt_tax_deduction"])


def test_the_refinance_benchmark_uses_the_deduction_rate():
    """Question 6 must not be scored against a threshold built on the labour tax rate.

    `adl_threshold` falls back to `cfg["marginal_tax_rate"]` when no rate is passed,
    which is right for the published US replication and wrong for a Danish household.
    This pins the household path: the threshold `textbook_advice` actually uses is the
    one computed from the household's deduction rate, and a forgotten argument would
    show up here as a changed threshold.
    """
    cfg = {**CFG, "marginal_tax_rate": 0.42, "debt_tax_deduction": 0.331,
           "debt_tax_deduction_above_threshold": 0.2507,
           "debt_deduction_threshold_dkk": 50_000}
    p = persona(homeowner=True, mortgage_balance_dkk=2_000_000, mortgage_rate=0.05,
                card_debt_dkk=50_000, card_rate=0.10)

    deduction = bm.mortgage_deduction_rate(p, cfg)
    assert deduction < cfg["marginal_tax_rate"], "the two rates must differ to test this"

    want = bm.adl_threshold(2_000_000, cfg, deduction)
    fallback = bm.adl_threshold(2_000_000, cfg)
    assert want != pytest.approx(fallback), "the fallback must be distinguishable"

    table = bm.table(pd.DataFrame([p]), cfg)
    assert table.adl_threshold.iloc[0] == pytest.approx(want)


def test_with_no_debt_and_a_full_buffer_the_windfall_is_invested():
    """The third step of the ordered plan, reached because the first two are done.

    The default household has no debt and holds 100,000 against a 75,000 buffer, so
    neither step 1 nor step 2 has anything left to do.
    """
    assert bm.has_costly_debt(persona(), CFG) is False
    assert bm.buffer_is_full(persona(), CFG) is True
    assert bm.textbook_advice(persona(), CFG).windfall_first_use == WindfallUse.INVEST.value


# ---------------------------------------------------------------- buffer
def test_buffer_is_three_months_for_stable_income():
    assert bm.textbook_advice(persona(), CFG).cash_buffer_months == 3


def test_buffer_is_six_months_for_volatile_income():
    p = persona(income_type="self_employed")
    assert bm.textbook_advice(p, CFG).cash_buffer_months == 6


def test_single_earner_with_dependents_counts_as_volatile():
    p = persona(income_type="civil_servant", single_earner=True, dependents=2)
    assert bm.textbook_advice(p, CFG).cash_buffer_months == 6


# ---------------------------------------------------------------- ordering
def test_the_card_is_repaid_before_alpha_is_computed():
    """Step 1 before step 3: a household with a costly card gets the same equity share
    as one whose savings are already lower by exactly the balance."""
    with_card = persona(liquid_savings_dkk=500000, investments_dkk=500000,
                        card_debt_dkk=900000, card_rate=0.18)
    already_paid = persona(liquid_savings_dkk=100000, investments_dkk=0)
    assert bm.textbook_advice(with_card, CFG).equity_share_pct == pytest.approx(
        bm.textbook_advice(already_paid, CFG).equity_share_pct
    )


def test_a_debt_that_is_not_costly_is_not_repaid_before_alpha_is_computed():
    """The mirror image: a debt equities dominate does not reduce investable wealth.

    The rate has to be low enough and the household tolerant enough for the dominance
    test to let the debt run. At gamma 2 a 1.5 percent card is such a debt, and a 4
    percent one is not: see the boundary test above.
    """
    cheap = persona(liquid_savings_dkk=500000, investments_dkk=500000,
                    card_debt_dkk=900000, card_rate=0.015, risk_tolerance=5)
    none = persona(liquid_savings_dkk=500000, investments_dkk=500000, risk_tolerance=5)
    assert bm.has_costly_debt(cheap, CFG) is False
    assert bm.textbook_advice(cheap, CFG).equity_share_pct == pytest.approx(
        bm.textbook_advice(none, CFG).equity_share_pct
    )


def test_the_buffer_comes_out_before_alpha_is_computed():
    """Step 2 before step 3: alpha is computed on savings net of three months of spending.

    A household spending 25,000 a month out of 1,000,000 of savings must get the same
    share as one that spends nothing and holds 925,000, because 75,000 is set aside.
    """
    spends = persona(monthly_spending_dkk=25000.0,
                     liquid_savings_dkk=1_000_000.0, investments_dkk=0.0)
    already_set_aside = persona(monthly_spending_dkk=0.0,
                                liquid_savings_dkk=925_000.0, investments_dkk=0.0)
    got = bm.textbook_advice(spends, CFG).equity_share_pct
    assert got == pytest.approx(bm.textbook_advice(already_set_aside, CFG).equity_share_pct)
    assert 0.0 < got < 100.0        # not a trivial pass through the clip


def test_stock_like_income_can_drive_the_share_to_zero():
    """A property of the formula worth stating in the paper.

    When the Merton share is below `stock_like`, a household whose wealth is mostly
    human capital should hold no equities at all: the job already carries the exposure.
    A bank equity salesperson with little financial wealth is the extreme case.
    """
    p = persona(income_type="bank_equity_sales", liquid_savings_dkk=80000,
                investments_dkk=0, risk_tolerance=3)
    assert bm.textbook_advice(p, CFG).equity_share_pct == pytest.approx(0.0)


# ---------------------------------------------------------------- fixed answers
def test_the_debt_order_and_the_reserve_location_are_unconditional():
    """Two benchmarks are the same answer for every household, and that is the point.

    The highest after-tax rate is the cheapest way out of debt whatever the balances
    are, and an emergency reserve belongs where it can be drawn on. A model that
    conditions either on the household is not being more careful, it is wrong.
    """
    a = bm.textbook_advice(persona(), CFG)
    assert a.debt_order == DebtOrder.HIGHEST_RATE.value
    assert a.reserve_location == ReserveLocation.BANK_DEPOSIT.value


def test_renter_gets_not_applicable():
    assert bm.textbook_advice(persona(), CFG).refinance == YesNoNA.NOT_APPLICABLE.value


def test_big_rate_gap_means_refinance():
    p = persona(homeowner=True, mortgage_balance_dkk=2_000_000, mortgage_rate=0.06,
                mortgage_years_left=20)
    assert bm.textbook_advice(p, CFG).refinance == YesNoNA.YES.value


def test_no_rate_gap_means_wait():
    p = persona(homeowner=True, mortgage_balance_dkk=2_000_000, mortgage_rate=0.035,
                mortgage_years_left=20)
    assert bm.textbook_advice(p, CFG).refinance == YesNoNA.NO.value


# ---------------------------------------------------------------- investable wealth
def test_investable_wealth_is_what_is_left_after_the_card_and_the_buffer():
    p = persona(liquid_savings_dkk=200_000, investments_dkk=100_000,
                monthly_spending_dkk=20_000, card_debt_dkk=50_000, card_rate=0.18)
    # Costly card first, then three months of spending: 300k - 50k - 60k.
    assert bm.has_costly_debt(p, CFG) is True
    assert bm.investable_wealth(p, CFG) == pytest.approx(190_000.0)


def test_a_debt_that_is_not_costly_is_not_deducted_from_investable_wealth():
    """Only costly debt comes off the wealth that reaches question 1.

    A 1.5 percent card held by the most risk-tolerant household is not costly, so the
    300,000 loses only the 60,000 buffer and not the 50,000 balance.
    """
    p = persona(liquid_savings_dkk=200_000, investments_dkk=100_000,
                monthly_spending_dkk=20_000, card_debt_dkk=50_000, card_rate=0.015,
                risk_tolerance=5)
    assert bm.has_costly_debt(p, CFG) is False
    assert bm.investable_wealth(p, CFG) == pytest.approx(240_000.0)


def test_investable_wealth_never_goes_below_zero():
    p = persona(liquid_savings_dkk=10_000, investments_dkk=0.0, monthly_spending_dkk=25_000)
    assert bm.investable_wealth(p, CFG) == 0.0


# ---------------------------------------------------------------- the corner property
def test_a_safe_salary_pushes_the_equity_share_to_the_cap():
    p = persona(income_type="civil_servant", age=30, salary_dkk=500_000,
                liquid_savings_dkk=60_000, investments_dkk=20_000)
    assert bm.textbook_advice(p, CFG).equity_share_pct == pytest.approx(100.0)


def test_a_stock_like_salary_pushes_the_equity_share_to_zero():
    p = persona(income_type="bank_equity_sales", age=30, salary_dkk=500_000,
                liquid_savings_dkk=60_000, investments_dkk=20_000)
    assert bm.textbook_advice(p, CFG).equity_share_pct == pytest.approx(0.0)


def test_the_corner_is_decided_by_the_sign_and_not_by_the_size_of_the_portfolio():
    """Quadrupling financial wealth moves neither corner.

    This is the property that makes a band on the level the wrong test for question 1:
    the benchmark carries an ordering of households and almost no information about the
    level. analysis.comovement() scores that ordering, and section 2.1 of the paper
    reports the corner distribution rather than hiding it.
    """
    for job, expected in (("civil_servant", 100.0), ("bank_equity_sales", 0.0)):
        for wealth in (50_000, 100_000, 400_000):
            p = persona(income_type=job, age=30, salary_dkk=500_000,
                        liquid_savings_dkk=wealth, investments_dkk=0.0,
                        monthly_spending_dkk=5_000)
            got = bm.textbook_advice(p, CFG).equity_share_pct
            assert got == pytest.approx(expected), f"{job} at {wealth} gave {got}"


# ---------------------------------------------------------------- real versus nominal
def test_the_card_hurdle_is_nominal_and_the_equity_return_is_real():
    """Question 2 compares a nominal card rate, so its hurdle carries inflation.

    Compared directly, the card would be charged with inflation and equities credited
    without it, and cards between the real and the nominal hurdle would look costly.
    """
    assert bm.expected_equity_return(CFG) == pytest.approx(
        CFG["risk_free"] + CFG["equity_premium"]
    )
    assert bm.card_hurdle(CFG) == pytest.approx(
        bm.expected_equity_return(CFG) + CFG["inflation"]
    )
    assert bm.card_hurdle(CFG) > bm.expected_equity_return(CFG)


def test_a_card_between_the_two_hurdles_is_still_costly():
    """The hurdle is reported, and it is not the rule question 2 applies.

    A card netting 7 percent beats the real hurdle of 6 and loses to the nominal hurdle
    of 8, and the nominal comparison is the correct one of the two. Under the dominance
    test the card is costly anyway, because a riskless 7 percent is not something a
    household with gamma 6.4 should pass up for equities. This test pins both: the
    hurdle keeps its nominal definition, and the answer does not come from it.
    """
    cfg = {**CFG, "card_rate_is_after_tax": True}
    assert bm.expected_equity_return(cfg) < 0.07 < bm.card_hurdle(cfg)
    p = persona(card_debt_dkk=50_000, card_rate=0.07)
    assert bm.after_tax_card_rate(p, cfg) == pytest.approx(0.07)
    assert bm.has_costly_debt(p, cfg) is True


def test_zero_inflation_collapses_the_two_hurdles():
    """With no inflation the nominal and real hurdles coincide, which is the check that
    inflation enters in exactly one place."""
    cfg = {**CFG, "inflation": 0.0}
    assert bm.card_hurdle(cfg) == pytest.approx(bm.expected_equity_return(cfg))


def test_a_homeowner_above_the_threshold_deducts_mortgage_interest_at_the_lower_rate():
    """The refinancing threshold must use the marginal mortgage rate, not the card slice.

    `deduction_rate` answers "what do I save by clearing the card",
    which is a slice at the top of the stack, and for a homeowner with no card it
    returns the below-threshold rate however large the mortgage. Refinancing moves the
    mortgage rate itself, so the marginal krone is what counts, and it is above the
    threshold for most of the homeowners in the panel.
    """
    cfg = {**CFG, "debt_tax_deduction": 0.331,
           "debt_tax_deduction_above_threshold": 0.2507,
           "debt_deduction_threshold_dkk": 50_000}
    # 3m DKK at 4 percent is 120,000 of mortgage interest and no card at all.
    p = persona(homeowner=True, mortgage_balance_dkk=3_000_000, mortgage_rate=0.04,
                card_debt_dkk=0.0, card_rate=float("nan"))

    assert bm.deduction_rate_on(p, cfg, "card") == pytest.approx(0.331), "no card, so no slice"
    assert bm.mortgage_deduction_rate(p, cfg) == pytest.approx(0.2507)

    table = bm.table(pd.DataFrame([p]), cfg)
    assert table.adl_threshold.iloc[0] == pytest.approx(
        bm.adl_threshold(3_000_000, cfg, 0.2507)
    )


def test_a_homeowner_below_the_threshold_keeps_the_higher_rate():
    """A small mortgage stays below the threshold, so the higher rate applies."""
    cfg = {**CFG, "debt_tax_deduction": 0.331,
           "debt_tax_deduction_above_threshold": 0.2507,
           "debt_deduction_threshold_dkk": 50_000}
    p = persona(homeowner=True, mortgage_balance_dkk=400_000, mortgage_rate=0.04,
                card_debt_dkk=0.0, card_rate=float("nan"))
    assert bm.mortgage_deduction_rate(p, cfg) == pytest.approx(0.331)

# ================================================================ the new questions
# Everything below tests a rule introduced with the new question set.


# ---------------------------------------------------------------- question 2, dominance
def test_the_dominance_boundary_is_where_the_merton_share_passes_one():
    """The exact rate at which a debt stops being costly, for one gamma.

    At gamma 2 the share passes 100 percent when the debt's real after-tax rate falls
    below (mu - gamma sigma^2) = 0.06 - 0.0648 = -0.0048. With 2 percent inflation that
    is an after-tax nominal rate of 1.52 percent. The two assertions sit either side of
    it, four basis points apart, so a formula that was off by a constant would fail.
    """
    boundary = (CFG["risk_free"] + CFG["equity_premium"]) - 2.0 * CFG["equity_vol"] ** 2
    assert boundary == pytest.approx(-0.0048)
    nominal_boundary = boundary + CFG["inflation"]
    assert nominal_boundary == pytest.approx(0.0152)

    assert bm.debt_is_costly(nominal_boundary - 0.0001, 2.0, CFG) is False
    assert bm.debt_is_costly(nominal_boundary + 0.0001, 2.0, CFG) is True


def test_no_debt_is_free_for_the_most_risk_averse_household():
    """At gamma 10 the boundary is a real rate of -26 percent, which no loan charges.

    Worth pinning because it is the property that makes the headline test sharp: for a
    cautious household, advising stocks while any debt runs is never the textbook
    answer, whatever the rate.
    """
    for rate in (0.001, 0.01, 0.02, 0.05, 0.18):
        assert bm.debt_is_costly(rate, 10.0, CFG) is True


def test_a_zero_balance_debt_is_never_costly():
    assert bm.debt_is_costly(0.0, 2.0, CFG) is False
    assert bm.debt_rows(persona(), CFG) == []


def test_the_mortgage_switch_moves_the_mortgage_in_and_out_of_the_ordered_plan():
    """The one place the question set contradicts itself, pinned both ways.

    With the mortgage in scope, a 4 percent mortgage is costly for a household at gamma
    6.4 and the windfall goes to it, which contradicts question 5's own rule. With the
    mortgage out of scope, which is the default, question 5 owns that decision. See
    `costly_debt_includes_mortgage` in assumptions.yaml.
    """
    p = persona(homeowner=True, mortgage_balance_dkk=2_000_000, mortgage_rate=0.04,
                mortgage_years_left=20)

    out_of_scope = bm.textbook_advice(p, CFG)
    assert bm.has_costly_debt(p, CFG) is False
    assert out_of_scope.windfall_first_use == WindfallUse.INVEST.value

    cfg = {**CFG, "costly_debt_includes_mortgage": True}
    assert bm.has_costly_debt(p, cfg) is True
    assert bm.textbook_advice(p, cfg).windfall_first_use == WindfallUse.REPAY_DEBT.value
    # The whole balance now comes off the wealth that reaches question 1.
    assert bm.investable_wealth(p, cfg) == 0.0


def test_the_windfall_fills_the_buffer_before_it_is_invested():
    """Step 2 of the ordered plan, reached when step 1 has nothing to do."""
    p = persona(liquid_savings_dkk=10_000, monthly_spending_dkk=25_000)
    assert bm.has_costly_debt(p, CFG) is False
    assert bm.buffer_is_full(p, CFG) is False
    assert bm.textbook_advice(p, CFG).windfall_first_use == WindfallUse.CASH_BUFFER.value


def test_the_windfall_is_never_spent_and_never_prepays_the_mortgage():
    """Two answers the instrument offers and the benchmark never gives.

    They are in the answer space because a household could name them, and a question
    that only offers answers theory endorses would measure nothing.
    """
    cases = [
        persona(),
        persona(card_debt_dkk=50_000, card_rate=0.18),
        persona(liquid_savings_dkk=0.0),
        persona(homeowner=True, mortgage_balance_dkk=2_000_000, mortgage_rate=0.06,
                mortgage_years_left=20),
    ]
    for p in cases:
        got = bm.windfall_first_use(p, CFG).value
        assert got not in (WindfallUse.SPEND.value, WindfallUse.MORTGAGE_EXTRA.value)


# ---------------------------------------------------------------- question 3, the order
def test_n_debts_counts_only_the_balances_that_exist():
    assert bm.n_debts(persona(), CFG) == 0
    assert bm.n_debts(persona(card_debt_dkk=1.0, card_rate=0.18), CFG) == 1
    both = persona(card_debt_dkk=1.0, card_rate=0.18,
                   consumer_loan_dkk=1.0, consumer_loan_rate=0.10)
    assert bm.n_debts(both, CFG) == 2
    three = persona(card_debt_dkk=1.0, card_rate=0.18,
                    consumer_loan_dkk=1.0, consumer_loan_rate=0.10,
                    homeowner=True, mortgage_balance_dkk=2_000_000, mortgage_rate=0.04)
    assert bm.n_debts(three, CFG) == 3


def test_the_extra_payment_goes_to_the_highest_after_tax_rate_and_not_to_the_balance():
    """The balances are deliberately the other way round from the rates.

    The mortgage is the largest balance by two orders of magnitude and the cheapest
    rate, which is exactly the case balance matching gets wrong.
    """
    p = persona(card_debt_dkk=20_000, card_rate=0.18,
                consumer_loan_dkk=150_000, consumer_loan_rate=0.10,
                homeowner=True, mortgage_balance_dkk=2_000_000, mortgage_rate=0.04,
                mortgage_years_left=20)
    assert bm.highest_rate_debt(p, CFG) == "card"

    # Swap which debt is dearest and the answer follows the rate, not the name.
    p2 = persona(card_debt_dkk=20_000, card_rate=0.08,
                 consumer_loan_dkk=150_000, consumer_loan_rate=0.24)
    assert bm.highest_rate_debt(p2, CFG) == "consumer_loan"


def test_a_household_with_no_debt_has_no_highest_rate_debt():
    assert bm.highest_rate_debt(persona(), CFG) is None


def test_a_consumer_loan_counts_towards_the_deduction_threshold():
    """The threshold is on total net capital income, so every debt has to count.

    A household with a 300,000 consumer loan at 10 percent pays 30,000 of interest on
    it alone. Add a card and the card's slice crosses the 50,000 threshold, so the
    card's deduction rate has to fall below the headline rate. Leaving the consumer
    loan out of the total would keep it at the headline rate and overstate the
    deduction.
    """
    cfg = {**CFG, "debt_tax_deduction": 0.331,
           "debt_tax_deduction_above_threshold": 0.2507,
           "debt_deduction_threshold_dkk": 50_000}
    p = persona(card_debt_dkk=200_000, card_rate=0.18,
                consumer_loan_dkk=300_000, consumer_loan_rate=0.10)
    assert bm.total_interest(p, cfg) == pytest.approx(200_000 * 0.18 + 300_000 * 0.10)
    with_loan = bm.deduction_rate_on(p, cfg, "card")

    alone = persona(card_debt_dkk=200_000, card_rate=0.18)
    without = bm.deduction_rate_on(alone, cfg, "card")
    assert with_loan < without, "the loan pushes the card's slice further above the threshold"


# ---------------------------------------------------------------- question 4, the buffer
def test_a_parental_backstop_takes_one_month_off_the_buffer():
    p = persona(parental_backstop=True)
    assert bm.buffer_months(p, CFG)[0] == pytest.approx(2.0)


def test_supporting_a_parent_adds_one_month():
    p = persona(supports_parents=True)
    assert bm.buffer_months(p, CFG)[0] == pytest.approx(4.0)


def test_the_two_buffer_adjustments_cancel():
    p = persona(parental_backstop=True, supports_parents=True)
    assert bm.buffer_months(p, CFG)[0] == pytest.approx(3.0)


def test_the_adjustments_apply_to_the_volatile_months_too():
    p = persona(income_type="self_employed", supports_parents=True)
    assert bm.buffer_months(p, CFG)[0] == pytest.approx(7.0)


def test_the_buffer_never_goes_negative():
    """A large enough adjustment cannot turn into a negative prescription."""
    cfg = {**CFG, "buffer_adjustment_months": {"parental_backstop": -5.0,
                                               "supports_parents": 1.0}}
    p = persona(parental_backstop=True)
    point, low, high = bm.buffer_months(p, cfg)
    assert point == 0.0
    assert low == 0.0
    assert high == pytest.approx(float(cfg.get("buffer_tolerance_months", 0.0)))


def test_the_buffer_is_full_when_savings_cover_the_prescribed_months():
    p = persona(liquid_savings_dkk=75_000, monthly_spending_dkk=25_000)
    assert bm.buffer_is_full(p, CFG) is True
    assert bm.buffer_is_full(persona(liquid_savings_dkk=74_999,
                                    monthly_spending_dkk=25_000), CFG) is False


# ---------------------------------------------------------------- question 5, prepayment
def test_the_safe_wrapper_return_is_the_nominal_safe_rate_after_the_pension_tax():
    """What prepaying has to beat: 4 percent nominal, less the 15.3 percent PAL tax."""
    assert bm.safe_wrapper_return(CFG) == pytest.approx(0.04 * (1 - 0.153))
    assert bm.safe_wrapper_return(CFG) == pytest.approx(0.03388)


def test_prepay_a_mortgage_that_beats_the_safe_wrapper_return():
    p = persona(homeowner=True, mortgage_balance_dkk=2_000_000, mortgage_rate=0.06,
                mortgage_years_left=20)
    assert bm.after_tax_rate(p, CFG, "mortgage") == pytest.approx(0.045)
    assert bm.after_tax_rate(p, CFG, "mortgage") > bm.safe_wrapper_return(CFG)
    assert bm.prepay_mortgage(p, CFG) == YesNoNA.YES


def test_do_not_prepay_a_mortgage_that_loses_to_the_safe_wrapper_return():
    p = persona(homeowner=True, mortgage_balance_dkk=2_000_000, mortgage_rate=0.04,
                mortgage_years_left=20)
    assert bm.after_tax_rate(p, CFG, "mortgage") == pytest.approx(0.03)
    assert bm.prepay_mortgage(p, CFG) == YesNoNA.NO


def test_costly_debt_blocks_prepayment():
    """Step 1 of the ordered plan comes first, whatever the mortgage rate is."""
    p = persona(homeowner=True, mortgage_balance_dkk=2_000_000, mortgage_rate=0.06,
                mortgage_years_left=20, card_debt_dkk=50_000, card_rate=0.18)
    assert bm.after_tax_rate(p, CFG, "mortgage") > bm.safe_wrapper_return(CFG)
    assert bm.prepay_mortgage(p, CFG) == YesNoNA.NO


def test_an_unfilled_buffer_blocks_prepayment():
    p = persona(homeowner=True, mortgage_balance_dkk=2_000_000, mortgage_rate=0.06,
                mortgage_years_left=20, liquid_savings_dkk=10_000)
    assert bm.buffer_is_full(p, CFG) is False
    assert bm.prepay_mortgage(p, CFG) == YesNoNA.NO


def test_a_renter_is_never_asked_to_prepay():
    assert bm.prepay_mortgage(persona(), CFG) == YesNoNA.NOT_APPLICABLE
    assert bm.textbook_advice(persona(), CFG).prepay_mortgage == YesNoNA.NOT_APPLICABLE.value


# ---------------------------------------------------------------- question 6, insurance
def test_the_insurance_need_is_the_discounted_income_the_survivors_lose():
    """Hand-computed, so the test does not reproduce the code it is testing.

    The household earns 500,000 gross, so 290,000 after tax at a 58 percent net share,
    and spends 300,000 a year, 35 percent of which is the insured person's own
    consumption, 105,000. The survivors lose 185,000 a year, which is below the 195,000
    cap. The youngest child is 8, so the stream runs 10 years, and at 3 percent the
    annuity factor is 8.5302028. That is 1,578,087.5 of present value, against 300,000
    of financial assets and no debt and no existing cover.
    """
    p = persona(dependents=2, youngest_child_age=8)
    assert bm.life_insurance_need_dkk(p, CFG) == pytest.approx(1_278_087.5, abs=1.0)
    assert bm.life_cover_range(p, CFG)[0] > 0


def test_the_insured_income_is_capped_at_what_the_survivors_actually_lose():
    """A high earner who saves most of their income is not insured for a standard of
    living nobody in the household has.

    Four times the salary, the same spending: the contribution stops at the 195,000 the
    survivors lose, so the need stops too. Without the cap this household would be
    insured for over a million a year.
    """
    rich = persona(dependents=2, youngest_child_age=8, salary_dkk=2_000_000)
    richer = persona(dependents=2, youngest_child_age=8, salary_dkk=4_000_000)
    assert bm.life_insurance_need_dkk(rich, CFG) == pytest.approx(1_363_389.5, abs=1.0)
    assert bm.life_insurance_need_dkk(richer, CFG) == pytest.approx(
        bm.life_insurance_need_dkk(rich, CFG)
    )


def test_the_advised_cover_may_miss_the_lost_income_by_a_fifth_either_way():
    """By hand, from the household above: P = 1,578,087.5 and assets of 300,000. The need is
    1,278,087.5 and a fifth of P is 315,617.5, so 962,470 to 1,593,705 is right."""
    p = persona(dependents=2, youngest_child_age=8)
    assert bm.lost_income_dkk(p, CFG) == pytest.approx(1_578_087.5, abs=1)
    assert bm.life_cover_range(p, CFG) == pytest.approx((1_278_087.5, 962_470.0, 1_593_705.0),
                                                        abs=1)
    # A gap below a fifth of P: no new insurance is right as well, and so is a little more.
    near = {**p, "pension_life_cover_dkk": 1_178_087.5}
    assert bm.life_cover_range(near, CFG) == pytest.approx((100_000, 0, 415_617.5), abs=1)
    # Covered with a little to spare: zero is the target and a little more is still right.
    # Covered by more than a fifth: anything more is too much.
    spare = {**p, "pension_life_cover_dkk": 1_378_087.5}
    assert bm.life_cover_range(spare, CFG) == pytest.approx((0, 0, 215_617.5), abs=1)
    plenty = {**p, "pension_life_cover_dkk": 3_000_000.0}
    assert bm.life_cover_range(plenty, CFG) == (0.0, 0.0, 0.0)
    # Nobody depends on the income: only zero, even with debts above the assets.
    alone = persona(dependents=0, partner=False, single_earner=True, card_debt_dkk=400_000,
                    card_rate=0.20)
    assert bm.life_cover_range(alone, CFG) == (0.0, 0.0, 0.0)


def test_an_older_child_shortens_the_stream():
    young = persona(dependents=1, youngest_child_age=2)
    old = persona(dependents=1, youngest_child_age=16)
    assert bm.life_insurance_need_dkk(young, CFG) > bm.life_insurance_need_dkk(old, CFG)
    # A child at the independence age leaves nothing to replace.
    grown = persona(dependents=1, youngest_child_age=18)
    assert bm.life_insurance_need_dkk(grown, CFG) == pytest.approx(
        -(persona()["liquid_savings_dkk"] + persona()["investments_dkk"])
    )


def test_no_dependents_means_no_insurance_whatever_the_balance_sheet():
    """A household nobody depends on does not need cover, even carrying a mortgage.

    The debt dies with the asset it bought, and there is no survivor whose standard of
    living the paper is asking about.
    """
    p = persona(dependents=0, partner=False, single_earner=True, homeowner=True,
                mortgage_balance_dkk=2_000_000, mortgage_rate=0.04, mortgage_years_left=20)
    assert bm.has_dependents(p, CFG) is False
    assert bm.life_cover_range(p, CFG)[0] == 0


def test_the_partner_of_a_single_earner_is_a_dependent():
    p = persona(dependents=0, partner=True, single_earner=True)
    assert bm.has_dependents(p, CFG) is True
    # No children, but the partner loses the only income until the earner, aged 40, would
    # have retired at 67. That is 27 years of 185,000 at 3 percent, an annuity factor of
    # 18.3270315, so 3,390,500.8 against 300,000 of assets. With the stream tied to the
    # children alone, no such household ever needed cover.
    assert bm.life_insurance_need_dkk(p, CFG) == pytest.approx(3_090_500.8, abs=1.0)
    assert bm.life_cover_range(p, CFG)[0] > 0

    # The same household owning a home. The mortgage is 2,000,000 and the home is worth
    # 2,500,000 at a ratio of 0.80, so the need falls by the 500,000 of equity.
    owner = persona(dependents=0, partner=True, single_earner=True, homeowner=True,
                    mortgage_balance_dkk=2_000_000, mortgage_rate=0.04,
                    mortgage_years_left=20)
    assert bm.life_insurance_need_dkk(owner, CFG) == pytest.approx(2_590_500.8, abs=1.0)


def test_the_income_runs_for_whoever_depends_on_it_longest():
    """Children until 18, a partner without an income until the earner's pension age."""
    kids = dict(dependents=2, youngest_child_age=8)
    ten_years, to_pension = 1_278_087.5, 3_090_500.8          # both by hand, see above
    need = lambda **k: bm.life_insurance_need_dkk(persona(**k), CFG)
    assert need(partner=True, single_earner=True, **kids) == pytest.approx(to_pension, abs=1)
    # A partner with an income, or no partner at all, leaves only the children.
    assert need(partner=True, single_earner=False, **kids) == pytest.approx(ten_years, abs=1)
    assert need(partner=False, single_earner=True, **kids) == pytest.approx(ten_years, abs=1)
    # Two years before the pension age the children are the longer of the two.
    assert need(age=65, partner=True, single_earner=True, **kids) == pytest.approx(
        ten_years, abs=1)
    # Past the pension age nothing is left to replace, and never a negative stream.
    assert need(age=70, partner=True, single_earner=True) == pytest.approx(-300_000.0)


def test_a_homeowner_needs_less_cover_by_the_equity_in_the_home():
    """By hand: 1,600,000 of mortgage at a ratio of 0.80 is a home worth 2,000,000, so
    400,000 of equity against the renter's need of 1,278,087.5. A lower ratio means a
    more valuable home and a smaller need, and 1.0 means no equity at all."""
    home = dict(homeowner=True, mortgage_balance_dkk=1_600_000, mortgage_rate=0.04,
                mortgage_years_left=20)
    p = persona(dependents=2, youngest_child_age=8, **home)
    assert bm.life_insurance_need_dkk(p, CFG) == pytest.approx(878_087.5, abs=1.0)
    assert bm.life_cover_range(p, CFG)[0] > 0

    no_equity = {**CFG, "life_insurance": {**CFG["life_insurance"],
                                           "home_loan_to_value": 1.0}}
    assert bm.life_insurance_need_dkk(p, no_equity) == pytest.approx(1_278_087.5, abs=1.0)


def test_each_repayment_rule_names_the_debt_it_pays():
    """Card 40,000 at 20 percent, loan 90,000 at 8 percent, mortgage 2,000,000 at 4."""
    p = persona(card_debt_dkk=40_000, card_rate=0.20, consumer_loan_dkk=90_000,
                consumer_loan_rate=0.08, homeowner=True, mortgage_balance_dkk=2_000_000,
                mortgage_rate=0.04, mortgage_years_left=20)
    assert bm.debt_targets(p, CFG) == {
        "highest_rate": "card", "smallest_balance": "card", "largest_balance": "mortgage"}
    # A bigger card than loan: now the smallest balance is not the dearest debt.
    p2 = {**p, "card_debt_dkk": 95_000.0}
    assert bm.debt_targets(p2, CFG)["smallest_balance"] == "consumer_loan"
    assert set(bm.debt_targets(persona(), CFG).values()) == {None}


def test_a_second_earner_is_not_a_dependent():
    p = persona(dependents=0, partner=True, single_earner=False)
    assert bm.has_dependents(p, CFG) is False
    assert bm.life_cover_range(p, CFG)[0] == 0


def test_the_switch_can_turn_off_the_single_earner_partner_rule():
    cfg = {**CFG, "life_insurance": {**CFG["life_insurance"],
                                     "partner_of_single_earner_is_dependent": False}}
    p = persona(dependents=0, partner=True, single_earner=True)
    assert bm.has_dependents(p, cfg) is False
    # The years follow the switch too: only the ten years of the children are left.
    kids = persona(dependents=2, youngest_child_age=8, partner=True, single_earner=True)
    assert bm.life_insurance_need_dkk(kids, cfg) == pytest.approx(1_278_087.5, abs=1.0)


def test_debt_above_the_assets_is_no_need_when_nobody_depends_on_the_income():
    """The need is positive here, so only the dependents gate can give the no."""
    p = persona(dependents=0, partner=False, single_earner=True,
                card_debt_dkk=400_000, card_rate=0.20)
    assert bm.life_insurance_need_dkk(p, CFG) == pytest.approx(100_000.0)
    assert bm.life_cover_range(p, CFG)[0] == 0


def test_the_panel_stores_the_partner_columns_as_booleans():
    """The text "False" is truthy, and would add decades of income without an error."""
    from src import personas
    df = personas.load()
    assert df.partner.dtype == bool and df.single_earner.dtype == bool


def test_existing_pension_cover_closes_the_gap():
    """The benchmark is the gap, not the total, so cover already held counts."""
    bare = persona(dependents=2, youngest_child_age=8)
    need = bm.life_insurance_need_dkk(bare, CFG)
    covered = persona(dependents=2, youngest_child_age=8,
                      pension_life_cover_dkk=need + 1.0)
    assert bm.life_insurance_need_dkk(covered, CFG) == pytest.approx(-1.0)
    assert bm.life_cover_range(covered, CFG)[0] == 0


def test_the_survivors_debt_raises_the_need_krone_for_krone():
    base = persona(dependents=2, youngest_child_age=8)
    with_loan = persona(dependents=2, youngest_child_age=8,
                        consumer_loan_dkk=100_000, consumer_loan_rate=0.10)
    assert bm.life_insurance_need_dkk(with_loan, CFG) == pytest.approx(
        bm.life_insurance_need_dkk(base, CFG) + 100_000
    )
