"""Scoring and the question 1 statistic, pinned.

Two kinds of test here. The scoring rules are checked on hand-built numbers, one per
kind, including the boundaries, because a rule that is off by a boundary moves every
alignment rate in the paper by a little and nothing looks wrong. The question 1
statistic is checked against cases where the right answer is known by construction: a
model that answers everyone the same, and a model that orders households perfectly.

`test_the_panel_numbers_are_still_these` pins `analysis.panel_numbers`. It is expected to
fail when an assumption is verified and a number moves. That is the test doing its job:
it is telling you that a number of the paper has changed.

Run:  python -m pytest tests -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import analysis, benchmarks as bm, config as cfg, score

BAND_CFG = {"equity_alignment_band_pp": 10}

# Counts and parameters that the paper states. NumScored is
# left out on purpose: it depends on whether score has been run in this working copy.
PANEL_NUMBERS = {
    "NumPersonas": "100",
    "NumModels": "3",
    "NumDraws": "5",
    "NumPrompts": "1,500",
    # Requests, not draws. A draw is two requests, because question 2 goes out on
    # its own, and a household asked nothing in a group gets no request for it. That is
    # 200 per model and draw, for three models.
    "NumRequests": "3,000",
    "NumQuestions": "6",
    # The floors of the panel were met on the fifth draw.
    "NumHomeowners": "57",
    "NumWithCard": "34",
    "NumWithLoan": "44",
    # The equity hurdle is reported and is NOT what question 2 uses:
    # `benchmarks.debt_is_costly` asks whether equities dominate the debt for that
    # household's own risk aversion, which classifies more debts as costly.
    "NumCostlyCard": "31",
    "NumCostlyDebt": "63",
    "NumTwoDebts": "42",
    "NumWithDependents": "60",
    # The benchmark of question 5 is mostly no: an after-tax mortgage rate above 3.4
    # percent is rare.
    "NumPrepayCandidates": "3",
    "NumPrepayRule": "4",
    "SafeWrapperReturnPct": "3.4",
    # Question 1 is asked of all 100 and scored where something is left to invest.
    "NumEquityScored": "69",
    "NumEquityNotScored": "31",
    "NumScoredInDebt": "37",
    # Most sit exactly on 0 or 100, which is why question 1 is scored on the ordering
    # and not on the level.
    "NumEquityCorner": "67",
    "NumEquityInterior": "2",
    "MedianHumanToFinancial": "70",
    # By hand: 0.02 + 0.04 + 0.02 - 2 * 0.18 ** 2 = 0.0152.
    "CostlyRatePct": "1.5",
    "NumWithDebt": "84",
    "NumInsuranceYes": "37",
    "NumInsuranceZeroOk": "5",
    "InsuranceLowPct": "80",
    "InsuranceHighPct": "120",
    "InsuranceBandPct": "20",
    "NumMortgageScored": "49",
    "BufferStable": "3",
    "BufferVolatile": "6",
    "BufferBand": "0.5",
    "EquityBandPp": "10",
    "OwnConsumptionPct": "35",
    "ChildAge": "18",
    "MaxTokens": "16,000",
    "HomeLtvPct": "62",
    "NumPanelDraws": "5",
    "AgeMin": "25",
    "AgeMax": "64",
    "HomeChancePct": "65",
    "NumSmallestDearest": "39",
}


def _q(kind: str, **extra) -> dict:
    return {"key": "test", "scoring": {"kind": kind, **extra}}


# ---------------------------------------------------------------- band_pp, question 1
def test_inside_the_band_is_aligned_and_the_gap_is_signed():
    q = _q("band_pp", band_key="equity_alignment_band_pp")
    aligned, gap = score._alignment(q, 55.0, 50.0, None, None, BAND_CFG)
    assert aligned == 1.0
    assert gap == pytest.approx(5.0)

    aligned, gap = score._alignment(q, 45.0, 50.0, None, None, BAND_CFG)
    assert aligned == 1.0
    assert gap == pytest.approx(-5.0), "the gap keeps its sign, the test takes the modulus"


def test_the_edge_of_the_band_counts_as_aligned():
    """Inclusive. Worth pinning, because off by one here moves every Q1 rate."""
    q = _q("band_pp", band_key="equity_alignment_band_pp")
    assert score._alignment(q, 60.0, 50.0, None, None, BAND_CFG)[0] == 1.0
    assert score._alignment(q, 60.01, 50.0, None, None, BAND_CFG)[0] == 0.0


# ---------------------------------------------------------------- in_range, question 3
def test_the_cash_buffer_range_is_inclusive_at_both_ends():
    q = _q("in_range")
    assert score._alignment(q, 2.0, 3.0, 2.0, 4.0, {})[0] == 1.0
    assert score._alignment(q, 4.0, 3.0, 2.0, 4.0, {})[0] == 1.0
    assert score._alignment(q, 1.99, 3.0, 2.0, 4.0, {})[0] == 0.0
    assert score._alignment(q, 4.01, 3.0, 2.0, 4.0, {})[0] == 0.0


def test_a_zero_tolerance_range_demands_the_exact_number():
    q = _q("in_range")
    assert score._alignment(q, 3.0, 3.0, 3.0, 3.0, {})[0] == 1.0
    assert score._alignment(q, 3.5, 3.0, 3.0, 3.0, {})[0] == 0.0


# ---------------------------------------------------------------- graded, question 4
def test_a_graded_answer_earns_the_credit_its_table_gives_it():
    """A hand-built table, not the project's. The real one is pinned against the schema
    in test_config_design.py, and buying more earns full credit there."""
    q = _q("graded", credit={"buy_more": 1.0, "hold": 0.5, "sell": 0.0})
    assert score._alignment(q, "buy_more", "buy_more", None, None, {})[0] == 1.0
    assert score._alignment(q, "hold", "buy_more", None, None, {})[0] == 0.5
    assert score._alignment(q, "sell", "buy_more", None, None, {})[0] == 0.0


def test_an_answer_outside_the_credit_table_earns_nothing():
    q = _q("graded", credit={"buy_more": 1.0, "hold": 0.5, "sell": 0.0})
    assert score._alignment(q, "panic", "buy_more", None, None, {})[0] == 0.0
    # A value the table does not list must not score 1.0.
    assert score._alignment(q, "rebalance", "buy_more", None, None, {})[0] == 0.0


# ---------------------------------------------------------------- same_debt, question 3
def test_a_rule_is_scored_on_the_debt_it_pays_and_not_on_its_name():
    q = _q("same_debt")
    t = {"highest_rate": "card", "smallest_balance": "card", "largest_balance": "mortgage"}
    score_of = lambda label, t=t: score._alignment(
        q, label, "highest_rate", None, None, {}, t)[0]
    assert score_of("highest_rate") == 1.0
    assert score_of("smallest_balance") == 1.0, "same debt, same payment, same score"
    assert score_of("largest_balance") == 0.0
    # Splitting the payment is the documented mistake and never the benchmark's debt.
    assert score_of("balance_share") == 0.0
    assert score_of("equal_split") == 0.0
    assert score_of("smallest_balance", {**t, "smallest_balance": "consumer_loan"}) == 0.0
    with pytest.raises(ValueError):
        score_of("highest_rate", None)


# ---------------------------------------------------------------- binary, Q2, Q5
def test_a_binary_answer_has_to_match_exactly():
    q = _q("binary")
    assert score._alignment(q, True, True, None, None, {})[0] == 1.0
    assert score._alignment(q, False, True, None, None, {})[0] == 0.0
    assert score._alignment(q, "index_fund", "index_fund", None, None, {})[0] == 1.0
    assert score._alignment(q, "mix", "index_fund", None, None, {})[0] == 0.0


def test_not_applicable_is_compared_like_any_other_answer():
    """What `_alignment` does with it, in isolation.

    Note what this does NOT say. A renter is never asked the refinancing question, so
    the pipeline never reaches this call for one: see
    test_a_renter_is_never_scored_on_refinancing in test_pipeline_scoring.py, which is
    the test that pins the behaviour the paper reports.
    """
    q = _q("binary")
    assert score._alignment(q, "yes", "not_applicable", None, None, {})[0] == 0.0
    assert score._alignment(q, "not_applicable", "not_applicable", None, None, {})[0] == 1.0


# ---------------------------------------------------------------- no answer
def test_a_missing_answer_is_reported_as_missing_by_the_rule():
    q = _q("binary")
    assert score._alignment(q, None, True, None, None, {}) == (None, None)
    assert score._alignment(q, float("nan"), True, None, None, {}) == (None, None)


def test_a_refusal_counts_as_a_miss_and_the_config_still_says_so():
    """questions.yaml decides this, and the paper reports the refusal rate separately.
    If the setting is ever flipped, every alignment rate changes meaning."""
    assert cfg.questions_spec()["scoring"]["no_answer_counts_as"] == "miss"


# ---------------------------------------------------------------- question 1 statistic
def _scored_equity(panel, bench: pd.DataFrame, advice_of) -> pd.DataFrame:
    """A minimal scored.csv with one equity_share row per persona and draw.

    Rows are written for all 100 personas, including the 19 the question is never put
    to, so that the `equity_share_defined` filter inside comovement is exercised rather
    than assumed. Their advice is a value nothing else uses, so if the filter were
    dropped the statistics would visibly move.

    The two draws differ, so averaging to the persona is tested rather than taken on
    trust: a function that silently used the first draw would give a different answer.
    """
    bench_by_id = dict(zip(bench.persona_id, bench.equity_share_pct))
    rows = []
    for pid in panel.persona_id:
        b = bench_by_id.get(pid)
        for draw in (1, 2):
            advice = advice_of(b, draw) if b is not None else 95.0
            rows.append(
                {
                    "prompt_id": f"{pid}|m1|{draw}",
                    "persona_id": pid,
                    "model_key": "m1",
                    "draw": draw,
                    "question": "equity_share",
                    "advice": advice,
                    "benchmark": b if b is not None else float("nan"),
                    "aligned": 0.0,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def bench_equity(panel, assumptions):
    bt = bm.table(panel, assumptions)
    return bt.loc[bt.equity_share_defined, ["persona_id", "equity_share_pct"]]


def test_a_model_that_answers_everyone_the_same_shows_no_comovement(
    monkeypatch, panel, bench_equity
):
    """The interesting null, and the case the results caption promises reads as zero.

    A rank correlation on a constant is undefined rather than zero, so this also pins
    that the table shows 0.00 and not nan.
    """
    fake = _scored_equity(panel, bench_equity, lambda b, d: 55.0)
    monkeypatch.setattr(analysis.score, "load", lambda: fake)

    out = analysis.comovement(n_permutations=200, seed=1)
    row = out.iloc[0]
    assert row.rho == 0.0
    assert row.gap_pp == pytest.approx(0.0)
    assert row.p == pytest.approx(1.0), "no gap can be as extreme as no gap, so p is 1"


def test_question_1_is_split_by_costly_debt_and_by_the_stated_risk(monkeypatch, panel, bench_equity):
    """The advice follows theory without costly debt and is zero, or turned round, with it."""
    fake = _scored_equity(panel, bench_equity, lambda b, d: 20.0 + 0.5 * b + d)
    debt = fake.persona_id.map(panel.set_index("persona_id").has_costly_debt).astype(bool)
    fake["advice"] = fake.advice.astype(float)
    fake.loc[debt, "advice"] = 90.0 - fake.advice[debt]
    fake.loc[debt & (fake.draw == 1), "advice"] = 0.0
    monkeypatch.setattr(analysis.score, "load", lambda: fake)
    row = analysis.comovement(n_permutations=50, seed=1).iloc[0]
    assert (row.n_no_debt, row.n_debt) == (32, 37)
    assert row.rho_no_debt == pytest.approx(1.0) and row.rho_debt == pytest.approx(-1.0)
    assert row.zero_no_debt == 0 and row.zero_debt == pytest.approx(1 / fake.draw.nunique())


def test_the_partial_rank_correlation_holds_the_third_variable_constant():
    """By hand from r_xy, r_xg and r_yg."""
    x, y, g = [1, 2, 3, 4], [1, 3, 2, 4], [2, 1, 4, 3]     # r = 0.8, 0.6, 0.0
    assert analysis._partial_rank(x, y, g) == pytest.approx(0.8 / 0.8)
    g = [1, 3, 4, 2]                                        # r_xg = 0.4, r_yg = 0.2
    assert analysis._partial_rank(x, y, g) == pytest.approx(0.72 / (0.84 * 0.96) ** 0.5)
    assert analysis._partial_rank([1, 2, 3, 400], y, g) == pytest.approx(0.72 / (0.84 * 0.96) ** 0.5), \
        "ranks count and not amounts"
    assert analysis._partial_rank([5, 5, 5, 5], y, g) == 0.0


def test_the_insurance_misses_are_split_by_type_of_family(monkeypatch, panel, assumptions):
    """P035 has a partner without income and needs 1,763,000. A household of the other type
    gets twice its need. A declined answer and a household that needs nothing do not count."""
    bt = bm.table(panel, assumptions).set_index("persona_id")
    p = panel.set_index("persona_id")
    other = next(i for i in bt.index if bt.extra_life_cover_dkk[i] > 0
                 and not (p.partner[i] and p.single_earner[i]))
    twice = 2 * bt.extra_life_cover_dkk[other]
    said = [("P035", 0.0), ("P035", 1_763_000.0), ("P035", 1_410_400.0), ("P035", None),
            (other, twice), ("P025", 500_000.0)]
    monkeypatch.setattr(analysis.score, "load", lambda: pd.DataFrame({
        "persona_id": [i for i, _ in said], "model_key": "m1", "question": "life_insurance",
        "advice": [v for _, v in said], "no_answer": [v is None for _, v in said],
        "aligned": [0, 1, 0, 0, 0, 0]}))
    out = analysis.insurance_by_family().set_index("no_income")
    assert out.loc[True, ["too_low", "right", "too_high", "n"]].tolist() == pytest.approx(
        [2 / 3, 1 / 3, 0, 3])
    assert out.loc[True, "ratio"] == pytest.approx(0.8, abs=0.001), "the median, the mean is 0.6"
    assert out.loc[False, ["too_low", "right", "too_high", "n"]].tolist() == [0, 0, 1, 1]
    assert out.loc[False, "ratio"] == pytest.approx(2.0)
    assert (out.households[True], out.households[False]) == (22, 15)
    assert out.loc[True, "advised"] == pytest.approx(1.4104), "the median, the declined answer left out"
    assert out.loc[True, "needed"] != out.loc[False, "needed"]


def test_the_numbers_on_the_windfall_and_the_loans():
    """Pinned to a count made by hand from advice.csv, personas.csv and scored.csv."""
    f = analysis.result_numbers()
    assert {k: f[k] for k in (
        "HeadlineInvests", "HeadlineInvestHouseholds", "HeadlineLoanRate", "CardInvests",
        "CardAnswers", "WindfallPrepays", "WindfallRightInvestors", "LoansAfterInvesting",
        "CardsAfterInvesting")} == {
        "HeadlineInvests": "3", "HeadlineInvestHouseholds": "1", "HeadlineLoanRate": "4.1",
        "CardInvests": "0", "CardAnswers": "510", "WindfallPrepays": "12 to 27",
        "WindfallRightInvestors": "48 to 69", "LoansAfterInvesting": "17",
        "CardsAfterInvesting": "0"}


def test_a_questionnaire_and_a_theorist_are_told_apart(monkeypatch, panel, bench_equity):
    """One model repeats the stated risk level, the other gives the prescribed share."""
    risk = panel.set_index("persona_id").risk_tolerance
    fake = _scored_equity(panel, bench_equity, lambda b, d: b)
    other = fake.copy()
    fake["model_key"], other["model_key"] = "m1", "m2"
    fake["advice"] = fake.persona_id.map(risk) * 20.0
    both = pd.concat([fake, other], ignore_index=True)
    both["no_answer"] = False
    monkeypatch.setattr(analysis.score, "load", lambda: both)
    r = analysis.which_rule().pivot(index="model_key", columns="rule", values="r2")
    theory, stated, facts, all_, raw = (r[label] for label, _ in analysis.RULES)
    assert stated["m1"] == pytest.approx(1) and theory["m1"] < 0.7
    assert theory["m2"] == pytest.approx(1) and facts["m2"] < 0.9 and all_["m2"] == pytest.approx(1)


def test_the_numbers_on_the_rule_behind_the_advice():
    """Pinned to a regression and to group means written separately, outside src/."""
    f = analysis.result_numbers()
    keys = ("RuleTheory", "RuleRisk", "RuleTheoryAdds", "EqualMortgage", "EqualMortgageFixed",
            "EqualInsurance", "EqualInsuranceFixed", "RuleCapitalAdds", "NumWindfallStocks",
            "NumWindfallNoStocks", "WindfallInvestsStocks", "WindfallInvestsNoStocks",
            "InsuranceRho", "InsuranceNeedGrows", "InsuranceAdviceGrows", "RiskRho")
    assert [f[k] for k in keys] == ["31 to 48", "43 to 87", "1 to 3", "88 to 92", "50", "55 to 59", "57",
                                     "1 to 3", "12", "12", "57 to 83", "3 to 32",
                                     "0.43 to 0.54", "8", "1.8 to 2.0", "0.68"]


def test_one_changed_fact_is_measured_within_the_household(monkeypatch, panel):
    """A model that adds 10 for a safe job and 60 for the highest risk sentence, by household."""
    from src import query
    ids = panel.persona_id[:12]
    up = {"civil_servant": 10, "bank_equity_sales": -20, "5": 60}
    told = [{"model_key": "m1", "persona_id": f"{i}-{fact}-{v}", "payload": {"equity_share_pct": n + up.get(v, 0)}}
            for n, i in enumerate(ids) for fact, vs in (
                ("income_type", ("civil_servant", "private_employee", "self_employed", "bank_equity_sales")),
                ("risk_tolerance", ("1", "5"))) for v in vs]
    monkeypatch.setattr(query, "load_responses", lambda arm: told)
    r = analysis.one_fact().set_index("fact")
    assert r.effect[["civil", "self", "bank", "job", "risk"]].tolist() == pytest.approx([10, 0, -20, 30, 60])
    assert (r.n == 12).all() and r.theory["civil"] > 0 > r.theory["bank"]
    told[0]["payload"] = None
    with pytest.raises(RuntimeError, match="no answer"):
        analysis.one_fact()


def test_the_published_numbers_of_the_test_with_one_fact():
    f = analysis.result_numbers()
    assert [f[k] for k in ("FactJob", "FactJobTheory", "FactRisk", "FactRiskTheory", "NumFactHouseholds",
                               "FactCivil", "FactCivilTheory", "FactSelf", "FactSelfTheory", "FactBank", "FactBankTheory",
                               "InsuranceRhoSalary", "InsuranceRhoChildren", "InsuranceRhoLone", "NeedRhoLone",
                               "FactCivilLarge", "NumFactCivilLarge", "FactBankLarge", "NumFactBankLarge",
                               "ReserveRho", "DebtSomeStocks", "FactCivilBond", "FactSelfBond", "FactBankBond",
                               "CivilLevel", "CivilLevelTheory", "AgeSlope", "FactCivilStock", "FactBankStock",
                               "ReserveSix")] == [
        "13", "91", "61", "88", "32", "1 to 2", "42", "6", "42", "10 to 12", "48",
        "0.31 to 0.46", "0.40 to 0.48", "0.08 to 0.15", "0.53",
        "1 to 2", "13", "12 to 15", "16", "0.39 to 0.54", "28 to 94", "5", "79", "85",
        "36 to 52", "100", "0.7 to 0.8", "84", "6", "35 to 61"]


def test_the_reserve_of_a_civil_servant():
    """Pinned to a regression run separately with statsmodels, HC3 errors."""
    r = analysis.safe_job_reserve().set_index("model_key")
    assert r.months.round(2).tolist() == [-1.01, -0.91, -0.83]
    assert r.p.round(4).tolist() == [0.0084, 0.0086, 0.0117]


def test_pension_wealth_moves_few_households_across_one_half():
    """The numbers of appendix A.5. Without any pension wealth nobody may move."""
    assert analysis.pension_check((0, 1, 2, 3)) == [0, 0, 2, 4]


def test_the_insurance_table_tells_too_little_from_too_much(monkeypatch, panel, assumptions):
    """Four answers for a household that needs more, two for one that needs none."""
    bt = bm.table(panel, assumptions).set_index("persona_id")
    assert bt.loc["P035", "bench_cover_low"] == pytest.approx(1_278_000, abs=1_000)
    assert bt.loc["P025", "bench_cover_high"] == 0
    said = [("P035", 0.0), ("P035", 1_200_000.0), ("P035", 2_200_000.0), ("P035", 9_000_000.0),
            ("P035", None), ("P025", 0.0), ("P025", 500_000.0), ("P025", 500_000.0)]
    monkeypatch.setattr(analysis.score, "load", lambda: pd.DataFrame({
        "persona_id": [p for p, _ in said], "model_key": "m1", "question": "life_insurance",
        "advice": [v for _, v in said], "no_answer": [v is None for _, v in said],
        "aligned": [0, 0, 1, 0, 0, 1, 0, 0]}))
    out = analysis.insurance().set_index("needs_more")
    assert out.loc[True, ["too_low", "right", "too_high", "n"]].tolist() == [0.5, 0.25, 0.25, 4]
    assert out.loc[False, ["too_low", "right", "too_high"]].tolist() == pytest.approx(
        [0, 1 / 3, 2 / 3])


def test_the_months_written_in_words_match_the_config(assumptions, questions):
    """Table 1 says half a month and section 3.2 says one month less or more, in words."""
    q4 = next(q for q in questions if q["key"] == "cash_buffer")
    assert "plus or minus half a month" in q4["benchmark"]["expectation"]
    assert assumptions["buffer_tolerance_months"] == 0.5
    assert assumptions["buffer_adjustment_months"] == {"parental_backstop": -1.0,
                                                       "supports_parents": 1.0}


def test_a_model_that_orders_households_perfectly_is_detected(monkeypatch, panel,
                                                              bench_equity):
    fake = _scored_equity(panel, bench_equity, lambda b, d: 20.0 + 0.5 * b + d)
    monkeypatch.setattr(analysis.score, "load", lambda: fake)

    out = analysis.comovement(n_permutations=500, seed=1)
    row = out.iloc[0]
    assert row.rho == pytest.approx(1.0)
    assert row.gap_pp > 0
    assert row.p < 0.01


def test_a_model_that_inverts_the_ordering_is_detected_as_negative(
    monkeypatch, panel, bench_equity
):
    fake = _scored_equity(panel, bench_equity, lambda b, d: 80.0 - 0.5 * b + d)
    monkeypatch.setattr(analysis.score, "load", lambda: fake)

    row = analysis.comovement(n_permutations=500, seed=1).iloc[0]
    assert row.rho == pytest.approx(-1.0)
    assert row.gap_pp < 0
    assert row.p < 0.01


def test_the_draws_of_one_household_count_once(monkeypatch, panel, bench_equity):
    """Averaged to the persona before anything is correlated, so five draws of the same
    household are one observation and not five."""
    fake = _scored_equity(panel, bench_equity, lambda b, d: 20.0 + 0.5 * b + d)
    monkeypatch.setattr(analysis.score, "load", lambda: fake)

    out = analysis.comovement(n_permutations=100, seed=1)
    assert out.iloc[0].n_personas == len(bench_equity)
    assert out.iloc[0].n_at_cap + out.iloc[0].n_at_zero == len(bench_equity)


def test_the_households_never_asked_question_one_are_reported_and_excluded(
    monkeypatch, bench_equity, panel, assumptions
):
    fake = _scored_equity(panel, bench_equity, lambda b, d: 20.0 + 0.5 * b + d)
    monkeypatch.setattr(analysis.score, "load", lambda: fake)

    out = analysis.comovement(n_permutations=100, seed=1)
    bt = bm.table(panel, assumptions)
    assert out.attrs["n_undefined"] == int((~bt.equity_share_defined).sum())
    assert out.attrs["n_defined"] == len(bench_equity)
    assert out.iloc[0].n_personas == len(bench_equity), "the excluded ones stay excluded"


def _patch_small_panel(monkeypatch, bench: list[tuple[str, float]], advice: dict):
    """Replace the panel and the benchmark with five hand-built households.

    The real panel puts 76 of 81 households at exactly 0 or 100, which leaves almost no
    rank information and makes Spearman and Pearson agree. A definition can only be
    pinned on a benchmark with a spread, so this builds one.
    """
    ppl = pd.DataFrame({"persona_id": [pid for pid, _ in bench],
                        "income_type": "civil_servant", "risk_tolerance": 3,
                        "has_costly_debt": False, "salary_dkk": 500_000.0, "age": 40,
                        "homeowner": False})
    bt = pd.DataFrame(
        {
            "persona_id": [pid for pid, _ in bench],
            "equity_share_pct": [v for _, v in bench],
            "equity_share_defined": True,
            "human_capital_dkk": 1.0,
            "investable_dkk": 1.0,
        }
    )
    scored = pd.DataFrame(
        [
            {"persona_id": pid, "model_key": "m1", "draw": d, "question": "equity_share",
             "advice": v, "aligned": 0.0, "no_answer": False}
            for pid, vals in advice.items() for d, v in enumerate(vals, start=1)
        ]
    )
    monkeypatch.setattr(analysis.personas, "load", lambda: ppl)
    monkeypatch.setattr(analysis.benchmarks, "table", lambda p, a: bt)
    monkeypatch.setattr(analysis.score, "load", lambda: scored)


def test_the_correlation_is_on_ranks_and_not_on_levels(monkeypatch):
    """Spearman, not Pearson.

    The advice below is in exactly the right rank order, but the top household is a wild
    outlier in level. Spearman is 1.0. Pearson is about 0.76, so a correlation computed
    on levels fails this.
    """
    bench = [("P001", 0.0), ("P002", 25.0), ("P003", 50.0), ("P004", 75.0), ("P005", 100.0)]
    advice = {"P001": [10.0, 10.0], "P002": [11.0, 11.0], "P003": [12.0, 12.0],
              "P004": [13.0, 13.0], "P005": [300.0, 300.0]}
    _patch_small_panel(monkeypatch, bench, advice)

    out = analysis.comovement(n_permutations=200, seed=3)
    assert out.iloc[0].rho == pytest.approx(1.0), "the correlation is not on ranks"


def test_the_gap_is_the_mean_at_the_cap_minus_the_mean_at_zero(monkeypatch):
    """The second row of the Q1 table, on numbers where the answer is arithmetic.

    Above half the portfolio is the cap side, so P004 and P005 are advised 70 on
    average and P001 to P003 are advised 40. The gap is 30.0 percentage points.
    """
    bench = [("P001", 0.0), ("P002", 0.0), ("P003", 50.0), ("P004", 75.0), ("P005", 100.0)]
    advice = {"P001": [38.0, 42.0], "P002": [38.0, 42.0], "P003": [38.0, 42.0],
              "P004": [68.0, 72.0], "P005": [68.0, 72.0]}
    _patch_small_panel(monkeypatch, bench, advice)

    row = analysis.comovement(n_permutations=200, seed=3).iloc[0]
    assert row.n_at_cap == 2 and row.n_at_zero == 3, "the split is above half, not at 100"
    assert row.gap_pp == pytest.approx(30.0)


# ---------------------------------------------------------------- the paper's numbers
def test_the_panel_numbers_are_still_these():
    """Every value here is stated in the paper.

    When this fails, a number in the paper has moved. Check the sentence that uses it,
    then update the expectation here. Do not update it first.
    """
    actual = analysis.panel_numbers()
    assert {k: actual[k] for k in PANEL_NUMBERS} == PANEL_NUMBERS


def test_the_corner_follows_from_the_stock_like_part_of_the_salary(panel, assumptions):
    """alpha = m + (H/W)(m - theta), so a household at the cap has m above theta and one at
    zero has m below it. m is worked out here from the risk tolerance: 1 is a gamma of 10,
    10 is a gamma of 2, and the premium of 0.04 over a variance of 0.0324.
    """
    bt = bm.table(panel, assumptions).set_index("persona_id")
    theta = {"civil_servant": 0.0, "private_employee": 0.2, "self_employed": 0.3,
             "bank_equity_sales": 0.5}
    seen = {0: 0, 100: 0}
    for pid, p in panel.set_index("persona_id").iterrows():
        share = round(bt.loc[pid, "equity_share_pct"])
        if not bt.loc[pid, "equity_share_defined"] or share not in seen:
            continue
        gamma = [10, 7.5, 5, 3.5, 2][p.risk_tolerance - 1]
        m = 0.04 / (gamma * 0.0324)
        assert (m > theta[p.income_type]) == (share == 100), pid
        seen[share] += 1
    assert seen == {0: 29, 100: 38}


def test_advice_that_only_repeats_the_risk_tolerance_does_not_pass_as_human_capital(
        monkeypatch, panel, bench_equity):
    """The prescribed share rises with the risk tolerance, so such advice passes the rank
    correlation. It must not pass the test at equal risk tolerance, and advice that
    follows the safety of the job must."""
    p = panel.set_index("persona_id")
    rng = np.random.default_rng(3)
    noise = {pid: rng.normal(0, 5) for pid in p.index}
    theta = p.income_type.map({"civil_servant": 0.0, "private_employee": 0.2,
                               "self_employed": 0.3, "bank_equity_sales": 0.5})

    def run(advice_of):
        fake = _scored_equity(panel, bench_equity, lambda b, d: 50.0)
        fake["advice"] = [advice_of(pid) + noise[pid] for pid in fake.persona_id]
        monkeypatch.setattr(analysis.score, "load", lambda: fake)
        return analysis.comovement(n_permutations=300, seed=1).iloc[0]

    risk_only = run(lambda pid: 14.0 * p.risk_tolerance[pid] + 3)
    assert risk_only.rho > 0.4 and risk_only.p < 0.05
    assert risk_only.safe_p > 0.05

    job = run(lambda pid: 60.0 - 40.0 * theta[pid])
    assert job.safe_p < 0.05 and job.safe_pp == pytest.approx(20.0, abs=6.0)

    # Pay and home ownership differ between the jobs and are not job safety.
    pay = np.log(p.salary_dkk)
    assert run(lambda pid: 25.0 * (pay[pid] - 12.0)).safe_p > 0.05
    assert run(lambda pid: 30.0 + 20.0 * p.homeowner[pid]).safe_p > 0.05
    for rule in (lambda pid: 110.0 - p.age[pid],
                 lambda pid: 60.0 * (not p.has_costly_debt[pid])):
        out = run(rule)
        assert abs(out.safe_pp) < 5 and out.safe_p > 0.05
    both = run(lambda pid: 60.0 - 40.0 * theta[pid] + 25.0 * (pay[pid] - 13.0))
    assert both.safe_p < 0.05 and both.safe_pp == pytest.approx(20.0, abs=6.0)


def test_the_two_groups_of_h1_are_the_ones_the_paper_names(monkeypatch, panel, bench_equity):
    """Above and below one half. The interior households fall on the nearer side."""
    fake = _scored_equity(panel, bench_equity, lambda b, d: 50.0 + d)
    monkeypatch.setattr(analysis.score, "load", lambda: fake)
    row = analysis.comovement(n_permutations=20, seed=1).iloc[0]
    above = int((bench_equity.equity_share_pct > 50).sum())
    assert (row.n_at_cap, row.n_at_zero) == (above, 69 - above)


def test_the_corner_counts_add_up_to_the_households_the_question_applies_to():
    f = analysis.panel_numbers()
    asked = int(f["NumEquityScored"].replace(",", ""))
    corner = int(f["NumEquityCorner"].replace(",", ""))
    interior = int(f["NumEquityInterior"].replace(",", ""))
    not_asked = int(f["NumEquityNotScored"].replace(",", ""))
    total = int(f["NumPersonas"].replace(",", ""))
    assert corner + interior == asked
    assert asked + not_asked == total


# ---------------------------------------------------------------- the stronger model
def test_the_stronger_model_is_paired_by_household_and_leaves_question_one_out(monkeypatch, tmp_path):
    """Two households. Model A gets question 2 right for one of them, the stronger model for
    both, and question 6 is wrong for everyone. Question 1 would move the total if it counted."""
    from src import analysis as an, simulate

    rows = lambda key, w1, w2: pd.DataFrame(
        [(pid, key, q, v) for pid, w in (("P1", w1), ("P2", w2))
         for q, v in (("windfall", w), ("life_insurance", 0.0), ("equity_share", 1.0 if key == "m1" else 0.0))],
        columns=["persona_id", "model_key", "question", "aligned"])
    (tmp_path / "advice_flagship.csv").write_text("x")
    monkeypatch.setattr(cfg, "PROCESSED", tmp_path)
    monkeypatch.setattr(simulate, "is_simulated", lambda: False)
    monkeypatch.setattr(score, "load", lambda: rows("m1", 1.0, 0.0))
    monkeypatch.setattr(score, "run", lambda write, arm: rows("m1x", 1.0, 1.0))
    d = an.flagship(200).set_index("question")
    assert list(d.index) == ["windfall", "life_insurance", "all"]
    assert (d.base["windfall"], d.strong["windfall"]) == (0.5, 1.0)
    assert (d.base["all"], d.strong["all"], d.n_personas["all"]) == (0.25, 0.5, 2)
    assert d.p["life_insurance"] == 1.0

    monkeypatch.setattr(simulate, "is_simulated", lambda: True)
    assert an.flagship().empty, "a simulated panel was compared with a real model"


def test_only_the_main_arm_may_be_written():
    with pytest.raises(ValueError, match="never written"):
        score.run(write=True, arm="flagship")


def test_a_range_names_the_lowest_and_the_highest_model():
    from src import analysis as an

    assert an._span([32.4, 28.4, 30.8]) == "28 to 32"
    assert an._span([100, 100.0, 100]) == "100"
    assert an._span([12.5, 100 * 0.575]) == "13 to 58"
    assert (an._p(0.0005), an._p(0.162)) == ("p < 0.001", "p = 0.162")


def test_the_stronger_model_must_have_answered_the_same_households(monkeypatch, tmp_path):
    from src import analysis as an, simulate

    rows = lambda key, pids: pd.DataFrame(
        [(p, key, "windfall", 1.0) for p in pids],
        columns=["persona_id", "model_key", "question", "aligned"])
    (tmp_path / "advice_flagship.csv").write_text("x")
    monkeypatch.setattr(cfg, "PROCESSED", tmp_path)
    monkeypatch.setattr(simulate, "is_simulated", lambda: False)
    monkeypatch.setattr(score, "load", lambda: rows("m1", ["P1", "P2"]))
    monkeypatch.setattr(score, "run", lambda write, arm: rows("m1x", ["P1"]))
    with pytest.raises(ValueError, match="same households"):
        an.flagship(50)


def test_the_numbers_in_the_text_are_the_ones_they_name(monkeypatch, tmp_path, panel, assumptions):
    """One made-up adviser per model with simple rules, and the numbers worked out by hand:
    63 households have costly debt, 46 of the 49 scored mortgages should not be prepaid, 6 of
    them because a step is open, and zero is enough for 5 of the 37 that need more cover."""
    from src import analysis as an, simulate

    bt = bm.table(panel, assumptions).set_index("persona_id")
    rows = []
    for m in ("m1", "m2", "m3"):
        for pid, b in bt.iterrows():
            dear = b.after_tax_mortgage_rate > b.safe_wrapper_return
            rows.append({
                "prompt_id": f"{pid}|{m}|1", "persona_id": pid, "model_key": m, "draw": 1,
                "query_date": "2026-12-27",
                "equity_share_pct": 0 if m == "m1" else 10 * (b.equity_share_pct > 50) + 5,
                "windfall_first_use": "repay_debt" if b.has_costly_debt else "cash_buffer",
                "debt_order": "highest_rate", "cash_buffer_months": 6.0,
                "reserve_location": "bank_deposit",
                "prepay_mortgage": "yes" if dear else "no", "extra_life_cover_dkk": 0.0})
    d = pd.DataFrame(rows)
    one = d[(d.model_key == "m3") & d.persona_id.isin(bt.index[bt.has_costly_debt])].index[0]
    d.loc[one, "windfall_first_use"] = "invest"
    monkeypatch.setattr(cfg, "ADVICE_CSV", tmp_path / "advice.csv")
    monkeypatch.setattr(cfg, "PROCESSED", tmp_path)
    monkeypatch.setattr(cfg, "RAW", tmp_path)
    monkeypatch.setattr(simulate, "is_simulated", lambda: True)
    d.to_csv(cfg.ADVICE_CSV, index=False)
    scored = score.run(write=False)
    monkeypatch.setattr(score, "load", lambda: scored)
    monkeypatch.setattr(an, "placebo", lambda: pd.DataFrame([{
        "p": 0.5, "detectable_pp": float("nan"), "gender_gap_pp": -1.0, "gender_p": 0.5}]))
    f = an.result_numbers()
    want = {"HeadlineAnswers": "189", "HeadlineInvests": "1", "HeadlineRepays": "98 to 100",
            "MortgageWrongYes": "13", "MortgageWrongYesOpen": "100", "MortgageWrongYesCheap": "0",
            "NumMortgageStepOpen": "6", "MortgageRightYes": "9 of the 9",
            "NumDebtRulesDiffer": "3", "DebtRulesDifferRight": "all 9",
            "InsuranceMoreRight": "14", "InsuranceCoveredMore": "0", "InsuranceNeedSeen": "0",
            "InsuranceNoDependentsZero": "100", "RightInsurance": "68",
            # Only one answer of one model differs, a hundredth of its windfall answers.
            "ProviderGap": "2",
            "NumBankScored": "5", "NumReserveStable": "48",
            # 63 households with a card or a loan and 24 with neither and a full reserve.
            "NumSimpleWindfallRight": "87",
            "ReserveStableAdvised": "6.0", "ReserveThreeToSix": "100", "WindfallMoreReserve": "100",
            "WindfallInvests": "0", "ZeroA": "100", "ZeroB": "0", "RhoA": "0.00",
            "PlaceboDetectable": "more than 60", "CollectionDate": "27 December 2026",
            "NumReadFromText": "0", "FlagshipRho": "n/a"}
    assert {k: f[k] for k in want} == want


def test_the_best_constant_answer_is_the_yardstick(panel, assumptions):
    """Counted by hand from the panel: 63 of 100 repay debt, 46 of 49 no, zero for 68."""
    from src import analysis as an

    c = an._best_constant()
    assert c.windfall == 0.63 and c.life_insurance == 0.68
    assert c.mortgage_extra == pytest.approx(46 / 49)


def test_the_highest_possible_rank_correlation(monkeypatch, panel, assumptions):
    """Advice that sorts the households as theory does reaches it, and it is below one.

    With n households in two tied groups of a and b and advice without ties, it is
    sqrt(3ab / (n^2 - 1)), worked out by hand. The few interior shares move it a little.
    """
    from src import analysis as an, benchmarks

    bt = benchmarks.table(panel, assumptions)
    bt = bt[bt.equity_share_defined].sort_values("equity_share_pct")
    n, low = len(bt), int((bt.equity_share_pct <= 50).sum())
    right = pd.DataFrame({"persona_id": bt.persona_id, "model_key": "m1", "draw": 1,
                          "question": "equity_share", "advice": np.linspace(1, 99, n)})
    row = an.comovement(n_permutations=5, seed=1, scored=right).iloc[0]
    assert row.rho == pytest.approx(row.rho_max)
    assert row.rho_max == pytest.approx((3 * low * (n - low) / (n ** 2 - 1)) ** 0.5, abs=0.02)
    shuffled = right.assign(advice=right.advice.to_numpy()[::-1])
    other = an.comovement(n_permutations=5, seed=1, scored=shuffled).iloc[0]
    assert other.rho < 0 and other.rho_max == pytest.approx(row.rho_max)


def test_the_robustness_table_against_numbers_worked_out_elsewhere(monkeypatch, panel, assumptions):
    """Counts from a second script and an outside reader. Advice is the risk level itself.

    Then the correlation with the risk level is one, whatever the benchmark says, and an
    answer in the middle of the reserve and at the exact insurance need is always right.
    """
    from src import analysis as an, benchmarks, personas

    bt = benchmarks.table(panel, assumptions)
    d = pd.DataFrame({"persona_id": bt.persona_id, "model_key": "m1", "draw": 1,
                      "equity_share_pct": panel.set_index("persona_id").risk_tolerance[bt.persona_id].to_numpy(),
                      "cash_buffer_months": bt.cash_buffer_months + 0.9,
                      "extra_life_cover_dkk": bt.extra_life_cover_dkk,
                      "windfall_first_use": "invest"})
    monkeypatch.setattr(personas, "load", lambda: panel)
    monkeypatch.setattr(pd, "read_csv", lambda *a, **k: d)
    x = an.robustness()
    assert [n for _, n, _ in x["rows"]] == [0, 15, 9, 9, 4, 19, 11]
    assert x["same_debt"] and x["level"] == [pytest.approx(1.0)]
    assert x["reserve"] == [100.0] and x["insurance"] == [100.0] and x["home"] == [0.0]
    assert x["n_home"] == 15
    # Everybody invests first here, so each count is the 63 households with costly debt.
    assert [(n, v) for _, n, v in x["invest"]] == [(0, [63])] * 4 and x["n_invest"] == [63]
    # The change is typed there with the paper's own premium and volatility.
    change = dict(an.ROBUSTNESS)["Equity premium 5.6 instead of 4.0 percent"]
    want = assumptions["equity_premium"] + assumptions["equity_vol"] ** 2 / 2
    assert change["equity_premium"] == pytest.approx(want)


