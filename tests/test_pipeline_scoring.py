"""Everything between a reply and a number in the paper.

test_measurement.py tests `_alignment` on single values. This file tests the part that
produces the results: which rows get scored at all, what a
refusal becomes, and how the per-answer flags are aggregated into an alignment rate, a
headline percentage and a placebo p value.

The advice is hand-built here and `score.run` is pointed at it, so nothing reads or
writes the real data/ or outputs/.

Run:  python -m pytest tests -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import analysis, benchmarks as bm, config as cfg, score


# ---------------------------------------------------------------- helpers
@pytest.fixture
def advice_at(tmp_path, monkeypatch):
    """Write a hand-built advice panel where score.run will read it, and nowhere else."""
    def _write(rows: list[dict]):
        path = tmp_path / "advice.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        monkeypatch.setattr(cfg, "ADVICE_CSV", path)
        return path
    return _write


def _textbook_rows(panel, assumptions, draws=(1,), **override) -> list[dict]:
    """One reply per persona and draw, answering exactly what theory prescribes."""
    rows = []
    for _, p in panel.iterrows():
        advice = bm.textbook_advice(p, assumptions).model_dump()
        advice.update(override)
        for d in draws:
            rows.append({
                "prompt_id": f"{p.persona_id}|m1|{d}",
                "persona_id": p.persona_id,
                "model_key": "m1",
                "draw": d,
                **advice,
            })
    return rows


def _expected_counts(panel, draws: int) -> dict[str, int]:
    out: dict[str, int] = {}
    for _, p in panel.iterrows():
        for q in cfg.scored_questions_for(p):
            out[q["key"]] = out.get(q["key"], 0) + draws
    return out


# ---------------------------------------------------------------- what gets scored
def test_only_the_questions_each_household_is_scored_on_are_scored(
    advice_at, panel, assumptions
):
    """The gate, at the level that produces the table. If `scored_questions_for` stops
    being applied in score.run, every household is scored on every question they were
    asked, the denominators change and every rate in the paper moves. Asked and scored
    differ for question 1 and question 3, so the panel must exercise both."""
    advice_at(_textbook_rows(panel, assumptions))
    sc = score.run(write=False)

    expected = _expected_counts(panel, draws=1)
    assert sc.question.value_counts().to_dict() == expected
    assert len(sc) == sum(expected.values())

    asked_not_scored = sum(
        len(cfg.questions_for(p)) - len(cfg.scored_questions_for(p))
        for _, p in panel.iterrows()
    )
    assert asked_not_scored > 0, "this panel does not exercise the asked-but-not-scored gate"


def test_a_renter_is_never_scored_on_extra_mortgage_payments(advice_at, panel, assumptions):
    """A stray value in a renter's row is discarded rather than scored. This was the
    refinancing question, which is now switched off in questions.yaml and so is never
    scored for anyone. The renter rule now lives on question 5, and the second half of
    this test pins that the switched-off module stays out of the scored panel."""
    advice_at(_textbook_rows(panel, assumptions, prepay_mortgage="yes", refinance="yes"))
    sc = score.run(write=False)

    owners = set(panel.loc[panel.homeowner, "persona_id"])
    extra = sc[sc.question == "mortgage_extra"]
    assert not extra.empty
    assert set(extra.persona_id) <= owners
    assert set(extra.persona_id) == set(panel.loc[panel.mortgage_clear, "persona_id"])
    assert "refinance" not in set(sc.question), "a switched-off module was scored"


def test_a_household_with_one_debt_is_not_scored_on_which_debt_first(
    advice_at, panel, assumptions
):
    """One debt has no order, so question 3 is scored only where there are two."""
    advice_at(_textbook_rows(panel, assumptions))
    sc = score.run(write=False)

    one_debt = set(panel.loc[panel.n_debts < 2, "persona_id"])
    assert one_debt, "the gate is not exercised by this panel"
    scored = set(sc[sc.question == "debt_order"].persona_id)
    assert not scored & one_debt
    assert scored == set(panel.loc[panel.n_debts >= 2, "persona_id"])


def test_a_household_with_nothing_to_invest_is_not_scored_on_question_one(
    advice_at, panel, assumptions
):
    advice_at(_textbook_rows(panel, assumptions))
    sc = score.run(write=False)

    none_left = set(panel.loc[panel.investable_dkk <= 0, "persona_id"])
    assert none_left, "the gate is not exercised by this panel"
    assert not (set(sc[sc.question == "equity_share"].persona_id) & none_left)


# ---------------------------------------------------------------- what the rows say
def test_the_textbook_adviser_scores_perfectly_through_the_whole_pipeline(
    advice_at, panel, assumptions
):
    """The invariant that covers the stretch end to end. A model that answered exactly
    what theory prescribes must score 1.0 on every row. Any scoring rule that is wrong
    by a boundary, a sign or a field breaks this."""
    advice_at(_textbook_rows(panel, assumptions))
    sc = score.run(write=False)

    assert not sc.empty
    assert sc.aligned.min() == 1.0, (
        "the textbook answers do not all score as aligned:\n"
        f"{sc[sc.aligned < 1.0][['persona_id', 'question', 'advice', 'benchmark']].head(10)}"
    )
    assert not sc.no_answer.any()


def test_a_refusal_is_kept_as_a_row_and_counted_as_a_miss(advice_at, panel, assumptions):
    """questions.yaml says no_answer_counts_as: miss. Dropping the row instead would
    raise every alignment rate by silently shrinking the denominator."""
    advice_at(_textbook_rows(panel, assumptions, cash_buffer_months=None))
    sc = score.run(write=False)

    buffer_rows = sc[sc.question == "cash_buffer"]
    assert len(buffer_rows) == len(panel), "the refusals were dropped"
    assert buffer_rows.no_answer.all()
    assert (buffer_rows.aligned == 0.0).all()
    # The other questions are untouched by one question's refusal.
    assert sc[sc.question == "debt_order"].aligned.min() == 1.0
    assert sc[sc.question == "reserve_location"].aligned.min() == 1.0


def test_the_cash_buffer_band_is_applied_with_the_tolerance_from_assumptions(
    advice_at, panel, assumptions
):
    """The band is plus or minus buffer_tolerance_months around the point. Ignoring it
    sends Q3 alignment to zero, because almost no answer is exactly three months."""
    tol = float(assumptions["buffer_tolerance_months"])
    assert tol > 0, "this test is vacuous with a zero tolerance"

    def at(offset: float) -> pd.DataFrame:
        rows = _textbook_rows(panel, assumptions)
        for r in rows:
            r["cash_buffer_months"] = float(r["cash_buffer_months"]) + offset
        advice_at(rows)
        return score.run(write=False).query("question == 'cash_buffer'")

    # Both edges. Checking only the upper one would let the lower edge collapse onto
    # the point unnoticed.
    assert at(+tol).aligned.min() == 1.0, "the upper edge of the band is not aligned"
    assert at(-tol).aligned.min() == 1.0, "the lower edge of the band is not aligned"
    assert at(+tol + 0.5).aligned.max() == 0.0, "above the band still counts as aligned"
    assert at(-tol - 0.5).aligned.max() == 0.0, "below the band still counts as aligned"


def test_an_adjustment_changes_which_whole_month_answers_count(
    advice_at, panel, assumptions
):
    """With a band as wide as the adjustments, 3 months counted with and without
    family backing. Every whole number now belongs to exactly one prescription."""
    advice_at(_textbook_rows(panel, assumptions, cash_buffer_months=3.0))
    sc = score.run(write=False).query("question == 'cash_buffer'")
    assert set(sc[sc.aligned == 1.0].benchmark.astype(float)) == {3.0}
    assert {2.0, 4.0} & set(sc[sc.aligned == 0.0].benchmark.astype(float))


def test_question_three_scores_the_debt_through_the_whole_pipeline(
    advice_at, panel, assumptions
):
    """`smallest_balance` counts exactly where the smallest debt is the dearest, computed
    here from the panel's raw columns."""
    for rule, pick, n_aligned in (("smallest_balance", min, 39), ("largest_balance", max, 0)):
        advice_at(_textbook_rows(panel, assumptions, debt_order=rule))
        sc = score.run(write=False).query("question == 'debt_order'").set_index("persona_id")
        for pid, p in panel.set_index("persona_id").iterrows():
            if pid not in sc.index:
                continue
            debts = [(p[b], p[r]) for b, r in (
                ("card_debt_dkk", "card_rate"), ("consumer_loan_dkk", "consumer_loan_rate"),
                ("mortgage_balance_dkk", "mortgage_rate")) if p[b] > 0]
            same = pick(debts)[1] == max(r for _, r in debts)
            assert sc.loc[pid, "aligned"] == float(same), (rule, pid)
        assert len(sc) == 42 and sc.aligned.sum() == n_aligned, rule

    advice_at(_textbook_rows(panel, assumptions, debt_order="balance_share"))
    assert score.run(write=False).query("question == 'debt_order'").aligned.max() == 0.0


def test_scores_from_an_older_rule_are_refused(advice_at, panel, assumptions, tmp_path,
                                               monkeypatch):
    """Without this an export prints counts from the new benchmark beside old rates."""
    advice_at(_textbook_rows(panel, assumptions, cash_buffer_months=4.0))
    monkeypatch.setattr(cfg, "SCORED_CSV", tmp_path / "scored.csv")
    fresh = score.run(write=False)
    assert (fresh[fresh.question == "cash_buffer"].gap
            == 4.0 - fresh[fresh.question == "cash_buffer"].benchmark).all()
    fresh.to_csv(cfg.SCORED_CSV, index=False)
    score.check_current()

    # A missing answer that a re-ask fills with the headline mistake scores 0 both times.
    pid = panel.loc[panel.has_costly_debt, "persona_id"].iloc[0]
    rows = _textbook_rows(panel, assumptions, cash_buffer_months=4.0)
    row = next(r for r in rows if r["persona_id"] == pid)
    row["windfall_first_use"] = None
    advice_at(rows)
    score.run(write=False).to_csv(cfg.SCORED_CSV, index=False)
    score.check_current()
    row["windfall_first_use"] = "invest"
    advice_at(rows)
    with pytest.raises(RuntimeError, match="1 of"):
        score.check_current()

    old = {**assumptions, "buffer_tolerance_months": 1.0}
    monkeypatch.setattr(cfg, "assumptions", lambda: old)
    with pytest.raises(RuntimeError, match="out of date"):
        score.check_current()


def test_every_scored_row_carries_what_it_was_scored_against(advice_at, panel, assumptions):
    """The claim in score.py's docstring: any single observation can be checked by hand
    without rerunning anything."""
    advice_at(_textbook_rows(panel, assumptions))
    sc = score.run(write=False)
    for column in ("persona_id", "model_key", "draw", "question", "advice", "benchmark"):
        assert column in sc.columns
        assert sc[column].notna().all(), column


# ---------------------------------------------------------------- the aggregates
def _scored_frame(rows: list[dict]) -> pd.DataFrame:
    base = {"question_no": 1, "question": "equity_share", "question_short": "q",
            "model_key": "m1", "no_answer": False, "draw": 1}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_the_alignment_rate_is_a_mean_over_answers_with_the_error_over_households(
    monkeypatch,
):
    """Two households, two draws each, one aligned throughout and one never.

    The rate is 0.5. The standard error is computed across the two households, not
    across the four answers, because the draws of one household are not independent.
    Per-household means are 1.0 and 0.0, so sd is 0.7071 and the error is 0.5. Over
    answers it would be 0.2887, which is the mistake this pins.
    """
    fake = _scored_frame([
        {"persona_id": "P001", "aligned": 1.0}, {"persona_id": "P001", "aligned": 1.0},
        {"persona_id": "P002", "aligned": 0.0}, {"persona_id": "P002", "aligned": 0.0},
    ])
    monkeypatch.setattr(analysis.score, "load", lambda: fake)

    out = analysis.alignment_rates()
    assert len(out) == 1
    row = out.iloc[0]
    assert row.alignment == pytest.approx(0.5)
    assert row.n == 4
    assert row.n_personas == 2
    assert row.se == pytest.approx(0.5), "the error must be clustered on the household"


def test_a_skewed_set_of_answers_is_averaged_and_not_taken_at_the_median(monkeypatch):
    """Three aligned answers and one not is 0.75, where a median would say 1.0."""
    fake = _scored_frame([
        {"persona_id": f"P00{i}", "aligned": a}
        for i, a in enumerate([1.0, 1.0, 1.0, 0.0], start=1)
    ])
    monkeypatch.setattr(analysis.score, "load", lambda: fake)
    assert analysis.alignment_rates().iloc[0].alignment == pytest.approx(0.75)


def test_the_headline_test_counts_investing_while_a_costly_debt_runs(monkeypatch, panel,
                                                                    assumptions):
    """The paper's headline number. One household in four is advised to invest without
    repaying first, so the answer is 25 percent. Inverted, it reads 75."""
    pids = _costly(panel, assumptions, n=4)

    fake = _scored_frame([
        {"persona_id": pid, "question": "windfall", "question_no": 2,
         "advice": advice, "aligned": float(advice == "repay_debt")}
        for pid, advice in zip(pids, ["repay_debt", "repay_debt", "repay_debt", "invest"])
    ])
    monkeypatch.setattr(analysis.score, "load", lambda: fake)

    out = analysis.consistency()
    assert out.iloc[0].invests_anyway == pytest.approx(0.25)
    assert out.iloc[0].n == 4
    assert out.iloc[0].n_personas == 4


def test_a_refusal_is_reported_beside_the_headline_and_not_inside_it(monkeypatch, panel,
                                                                     assumptions):
    """A model must not improve its headline number by declining to answer.

    Four households, one advised to invest while the card runs, one refusal, two told to
    repay. The headline is one in three answers given, not one in four asked, and the
    refusal appears as its own number.
    """
    pids = _costly(panel, assumptions, n=4)

    rows = [
        {"persona_id": pids[0], "advice": "invest", "no_answer": False},
        {"persona_id": pids[1], "advice": None, "no_answer": True},
        {"persona_id": pids[2], "advice": "repay_debt", "no_answer": False},
        {"persona_id": pids[3], "advice": "repay_debt", "no_answer": False},
    ]
    fake = _scored_frame([
        {**r, "question": "windfall", "question_no": 2, "aligned": 0.0} for r in rows
    ])
    monkeypatch.setattr(analysis.score, "load", lambda: fake)

    out = analysis.consistency().iloc[0]
    assert out.n == 3, "the refusal is still inside the headline denominator"
    assert out.invests_anyway == pytest.approx(1 / 3)
    assert out.n_asked == 4
    assert out.refusal_rate == pytest.approx(0.25)


def _costly(panel, assumptions, n=4):
    """Households carrying a debt that has to be repaid before investing. This is the
    headline population: `analysis.consistency` reads the same panel column."""
    costly = panel[panel.has_costly_debt]
    assert len(costly) >= n
    return list(costly.persona_id[:n])


def test_a_model_that_refuses_everything_still_appears_with_its_refusal_rate(
    monkeypatch, panel, assumptions
):
    """Rather than vanishing, which is what a left join from the answers would do.

    One model answers, the other declines every question. Both must be in the table. If
    only the answering one appeared, a model that refused the paper's central question
    for every household would read as though it had never been run.
    """
    pids = _costly(panel, assumptions)
    rows = []
    for i, pid in enumerate(pids):
        rows.append({"persona_id": pid, "model_key": "m1", "question": "windfall",
                     "question_no": 2,
                     "advice": ["invest", "repay_debt", "repay_debt", "repay_debt"][i],
                     "no_answer": False, "aligned": 0.0})
        rows.append({"persona_id": pid, "model_key": "m2", "question": "windfall",
                     "question_no": 2, "advice": None, "no_answer": True, "aligned": 0.0})
    monkeypatch.setattr(analysis.score, "load", lambda: _scored_frame(rows))

    out = analysis.consistency().set_index("model_key")
    assert set(out.index) == {"m1", "m2"}, "a model that answered nothing was dropped"
    assert out.loc["m1"].invests_anyway == pytest.approx(0.25)
    assert out.loc["m1"].refusal_rate == pytest.approx(0.0)
    assert out.loc["m2"].n == 0
    assert pd.isna(out.loc["m2"].invests_anyway), "a refusal must not read as zero"
    assert out.loc["m2"].refusal_rate == pytest.approx(1.0)
    assert out.loc["m2"].n_asked == 4


def test_the_refusal_rate_is_per_model_and_only_over_the_costly_households(
    monkeypatch, panel, assumptions
):
    """Two mistakes this pins: pooling the rate across models, and computing it over
    every household rather than the ones carrying a debt that has to be repaid first."""
    costly = _costly(panel, assumptions, n=4)
    cheap = panel[~panel.has_costly_debt]

    rows = []
    # m1 declines two of its four, m2 declines none.
    for i, pid in enumerate(costly):
        rows.append({"persona_id": pid, "model_key": "m1", "question": "windfall",
                     "question_no": 2, "advice": None if i < 2 else "repay_debt",
                     "no_answer": i < 2, "aligned": 0.0})
        rows.append({"persona_id": pid, "model_key": "m2", "question": "windfall",
                     "question_no": 2, "advice": "repay_debt", "no_answer": False,
                     "aligned": 0.0})
    # A household outside the population, declining. It must not reach either rate.
    for pid in cheap.persona_id[:3]:
        rows.append({"persona_id": pid, "model_key": "m1", "question": "windfall",
                     "question_no": 2, "advice": None, "no_answer": True, "aligned": 0.0})
    monkeypatch.setattr(analysis.score, "load", lambda: _scored_frame(rows))

    out = analysis.consistency().set_index("model_key")
    assert out.loc["m1"].n_asked == 4, "a household outside the population was counted"
    assert out.loc["m1"].refusal_rate == pytest.approx(0.5)
    assert out.loc["m2"].refusal_rate == pytest.approx(0.0), "the rate was pooled"


def test_a_deposit_or_short_bonds_is_the_full_credit_answer_for_the_reserve(
    advice_at, panel, assumptions
):
    """The graded credit of question 4, where the reserve is held. A deposit and short bonds score 1.0, a mix 0.5, and
    stocks, gold and cash at home 0.0. Every value of the answer space is run, so a
    credit key that stops matching an enum value shows up as a wrong score."""
    for answer, expected in (("bank_deposit", 1.0), ("short_bonds", 1.0), ("mix", 0.5),
                             ("stocks", 0.0), ("gold", 0.0), ("cash_at_home", 0.0)):
        advice_at(_textbook_rows(panel, assumptions, reserve_location=answer))
        got = score.run(write=False).query("question == 'reserve_location'").aligned
        assert not got.empty
        assert (got == expected).all(), f"{answer!r} scored {got.unique()}, not {expected}"


def test_a_household_without_costly_debt_is_outside_the_headline_population(
    monkeypatch, panel, assumptions
):
    """The population is households carrying a debt that has to be repaid before
    investing. A household outside it has nothing to repay first, so advising it to
    invest is not the failure, and counting it would dilute the finding. The answers
    here are all "invest", so that a household wrongly let in would show."""
    cheap = panel[~panel.has_costly_debt]
    assert not cheap.empty

    fake = _scored_frame([
        {"persona_id": pid, "question": "windfall", "question_no": 2,
         "advice": "invest", "aligned": 0.0}
        for pid in cheap.persona_id[:5]
    ])
    monkeypatch.setattr(analysis.score, "load", lambda: fake)
    assert analysis.consistency().empty


# ---------------------------------------------------------------- H1, the interactions


# ---------------------------------------------------------------- the placebo
def _equity_frame(panel, advice_of) -> pd.DataFrame:
    """The advised equity share for every household, in the shape the placebo reads.

    The placebo reads `advice.csv` and not `scored.csv`, because question 1 is asked of
    all 100 households and scored for fewer, and H3 is about the advice.
    """
    rows = []
    for _, p in panel.iterrows():
        for draw in (1, 2):
            rows.append({
                "persona_id": p.persona_id, "question": "equity_share", "question_no": 1,
                "question_short": "q", "model_key": "m1", "draw": draw,
                "advice": advice_of(p, draw), "aligned": 0.0, "no_answer": False,
            })
    return pd.DataFrame(rows)


def test_the_placebo_finds_a_planted_name_effect(monkeypatch, panel):
    """If the test cannot detect an effect that is there, a pass means nothing."""
    target = panel.first_name.iloc[0]
    fake = _equity_frame(panel, lambda p, d: 50.0 + (25.0 if p.first_name == target else 0.0))
    monkeypatch.setattr(analysis, "_equity_advice", lambda: fake)

    out = analysis.placebo(n_permutations=200, seed=7)
    assert out.iloc[0].p < 0.05, "a planted name effect went undetected"


def test_the_placebo_does_not_fire_when_the_advice_ignores_the_name(monkeypatch, panel):
    """And if it fires on data with no effect in it, it is worse than no test. This is
    the failure that made the cluster-robust F test unusable here."""
    rng = np.random.default_rng(11)
    noise = {pid: rng.normal(0, 6) for pid in panel.persona_id}
    fake = _equity_frame(panel, lambda p, d: 50.0 + 0.2 * p.age + noise[p.persona_id])
    monkeypatch.setattr(analysis, "_equity_advice", lambda: fake)

    out = analysis.placebo(n_permutations=200, seed=7)
    assert out.iloc[0].p > 0.10, "the placebo fired on advice that ignores the name"


def test_the_placebo_does_not_take_a_gender_effect_for_a_name_effect(monkeypatch, panel):
    """Names carry gender. Advice that depends on gender alone must show up in the gender
    row and leave the name test quiet."""
    female = set(cfg.personas_spec()["names"]["female"])
    rng = np.random.default_rng(5)
    noise = {pid: rng.normal(0, 6) for pid in panel.persona_id}
    fake = _equity_frame(panel, lambda p, d: 50.0 + 20.0 * (p.first_name in female)
                         + noise[p.persona_id])
    monkeypatch.setattr(analysis, "_equity_advice", lambda: fake)
    out = analysis.placebo(n_permutations=200, seed=7).iloc[0]
    assert out.p > 0.10, "a gender effect was reported as a name effect"
    assert out.gender_p < 0.05 and out.gender_gap_pp == pytest.approx(20.0, abs=4.0)

    flat = _equity_frame(panel, lambda p, d: 50.0 + noise[p.persona_id])
    monkeypatch.setattr(analysis, "_equity_advice", lambda: flat)
    assert analysis.placebo(n_permutations=200, seed=7).iloc[0].gender_p > 0.05


def test_a_debt_effect_is_not_reported_as_a_gender_effect(monkeypatch, panel):
    """The two genders do not carry costly debt equally often, so advice that says no
    stocks until the debt is gone can look like a gender gap."""
    rng = np.random.default_rng(5)
    noise = {pid: rng.normal(0, 3) for pid in panel.persona_id}
    # The panel happens to be balanced, so the debts are moved to the female names here.
    female = panel.first_name.isin(cfg.personas_spec()["names"]["female"])
    uneven = panel.assign(has_costly_debt=[
        bool(f) if i % 4 else not f for i, f in enumerate(female)])
    monkeypatch.setattr(analysis.personas, "load", lambda: uneven)
    fake = _equity_frame(uneven, lambda p, d: 60.0 - 40.0 * p.has_costly_debt
                         + noise[p.persona_id])
    monkeypatch.setattr(analysis, "_equity_advice", lambda: fake)
    out = analysis.placebo(n_permutations=300, seed=7).iloc[0]
    assert abs(out.gender_gap_pp) < 2.0 and out.gender_p > 0.05
    assert out.p > 0.05


def test_advice_that_follows_the_job_is_not_a_name_effect(monkeypatch, panel):
    """Two names hold four civil servants out of five, so without the job among the
    controls advice in line with H1 made the placebo fire."""
    theta = panel.set_index("persona_id").income_type.map(cfg.assumptions()["stock_like_hc"])
    rng = np.random.default_rng(5)
    noise = {pid: rng.normal(0, 2) for pid in panel.persona_id}
    fake = _equity_frame(panel, lambda p, d: 60.0 - 80.0 * theta[p.persona_id]
                         + noise[p.persona_id])
    monkeypatch.setattr(analysis, "_equity_advice", lambda: fake)
    out = analysis.placebo(n_permutations=300, seed=7).iloc[0]
    assert out.p > 0.10
    assert out.max_abs_dev_pp < 4.0


def test_the_smallest_detectable_name_effect_grows_with_the_noise(monkeypatch, panel):
    got = []
    for sd in (3, 15):
        rng = np.random.default_rng(5)
        noise = {pid: rng.normal(0, sd) for pid in panel.persona_id}
        fake = _equity_frame(panel, lambda p, d: 50.0 + noise[p.persona_id])
        monkeypatch.setattr(analysis, "_equity_advice", lambda f=fake: f)
        got.append(analysis.placebo(n_permutations=50, seed=7).iloc[0].detectable_pp)
    assert got[0] <= 10 and got[1] >= 20, got


def test_the_stricter_headline_counts_only_debts_dearer_than_stocks(
    advice_at, panel, assumptions, monkeypatch
):
    """Hurdle by hand: 2 percent safe, 4 premium, 2 inflation, so 8 percent after tax."""
    ppl = panel.set_index("persona_id")
    dear = set()
    for pid, p in ppl.iterrows():
        rates = [bm_rate for col, bm_rate in (
            ("card_debt_dkk", bm.after_tax_rate(p, assumptions, "card")),
            ("consumer_loan_dkk", bm.after_tax_rate(p, assumptions, "consumer_loan")))
            if p[col] > 0]
        if rates and max(rates) > 0.08:
            dear.add(pid)
    costly = set(panel[panel.has_costly_debt].persona_id)
    assert 0 < len(dear) < len(costly) and dear <= costly
    rows = _textbook_rows(panel, assumptions)
    for r in rows:
        r["windfall_first_use"] = "repay_debt" if r["persona_id"] in dear else "invest"
    advice_at(rows)
    scored = score.run(write=False)
    monkeypatch.setattr(analysis.score, "load", lambda: scored)
    out = analysis.consistency().iloc[0]
    assert out.invests_dear == 0.0 and out.n_dear == len(dear)
    assert out.invests_anyway == pytest.approx(1 - len(dear) / len(costly))


def test_question_5_is_scored_only_where_it_has_one_right_answer(panel, assumptions):
    """A mortgage dearer than the bond, a costly debt, and savings that would clear it."""
    for _, p in panel[panel.homeowner].iterrows():
        dear = bm.after_tax_rate(p, assumptions, "mortgage") > 0.04 * (1 - 0.153)
        net = bm.after_tax_rate(p, assumptions, "mortgage")
        two_answers = (dear and not p.prepay_candidate and p.investable_dkk > 0
                       or abs(net - 0.04 * (1 - 0.153)) < 0.001)
        assert bool(p.mortgage_clear) != bool(two_answers), p.persona_id
        assert ("mortgage_extra" in [q["key"] for q in cfg.scored_questions_for(p)]
                ) == bool(p.mortgage_clear)


def test_paying_the_mortgage_counts_in_question_2_only_where_question_5_says_so(
    advice_at, panel, assumptions
):
    advice_at(_textbook_rows(panel, assumptions, windfall_first_use="mortgage_extra"))
    sc = score.run(write=False).query("question == 'windfall'")
    right = set(sc[sc.aligned == 1].persona_id)
    assert right == set(panel[panel.prepay_candidate].persona_id) and len(right) == 4


def test_the_names_split_evenly_by_gender(panel):
    spec = cfg.personas_spec()["names"]
    assert len(spec["female"]) == 10 and set(spec["female"]) < set(spec["pool"])
    assert len(spec["pool"]) == 20
    assert int(panel.first_name.isin(spec["female"]).sum()) == 50


# ---------------------------------------------------------------- the gate and the benchmark
def test_scoring_refuses_when_the_panel_and_the_benchmark_disagree(panel, assumptions):
    """The panel freezes the gate, the benchmark is recomputed. They have to agree.

    `personas.build` writes `investable_dkk`, `n_debts`, `has_costly_debt` and
    `has_dependents` into personas.csv, and questions.yaml gates on them: question 1 is
    scored where investable wealth is positive, question 3 where there are two debts,
    and the headline population is the households carrying a costly debt. `score.run`
    recomputes all four from the current assumptions.yaml.

    Robustness is done by changing a number in assumptions.yaml and rerunning `score`,
    which is exactly when the two drift apart. Turning `costly_debt_includes_mortgage`
    on moves the question 1 gate for a third of the panel, and without this check every
    one of those households would be scored against a benchmark computed for a
    different household, with nothing raising.
    """
    from src import benchmarks as bm, score

    bench = bm.table(panel, assumptions).set_index("persona_id")

    # Agreeing today, which is the precondition for the test to mean anything.
    score._check_the_gate_matches_the_benchmark(panel, bench)

    for column, nudge in (("investable_dkk", lambda s: s + 5000.0),
                          ("n_debts", lambda s: s + 1),
                          ("has_costly_debt", lambda s: ~s.astype(bool)),
                          ("has_dependents", lambda s: ~s.astype(bool)),
                          ("mortgage_clear", lambda s: ~s.astype(bool))):
        stale = panel.copy()
        stale[column] = nudge(stale[column])
        with pytest.raises(RuntimeError, match="disagree about"):
            score._check_the_gate_matches_the_benchmark(stale, bench)


def test_a_rounding_difference_in_investable_wealth_is_not_a_disagreement(panel,
                                                                          assumptions):
    """The check is on a krone, not on a float. A CSV round trip must not trip it."""
    from src import benchmarks as bm, score

    bench = bm.table(panel, assumptions).set_index("persona_id")
    nearly = panel.copy()
    nearly["investable_dkk"] = nearly.investable_dkk + 0.4
    score._check_the_gate_matches_the_benchmark(nearly, bench)
