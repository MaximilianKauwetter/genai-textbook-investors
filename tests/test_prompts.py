"""The prompt is the instrument. These tests are about what reaches the model.

A field that quietly stops being rendered is the worst failure here. Nothing
raises, every reply still parses, the alignment rates still look plausible, and the
household the model answered is not the household the benchmark was computed for. The
golden files below pin the exact text for a few contrasting personas, and the loops pin
the property that matters for all 100: every number the benchmark uses is stated in the
prompt, and only the questions that apply are asked.

The golden personas, chosen to cover the gating and all four income types. Income type
is what decides the equity corner and the three or six month buffer, so a golden set
that is all civil servants would miss a household being described with the wrong job:

    P009   private employee, homeowner with only the mortgage, a partner who earns
    P025   bank equity sales, homeowner with only the mortgage, told to pay extra. In the
           paper's worked example
    P035   private employee with all three debts and every question. The paper prints this
           one in full
    P038   self-employed, a partner without an income, no cover
    P059   civil servant, renter with one loan, both buffer adjustments at once
    P075   private employee, renter alone with one loan, nothing left to invest
    P080   bank equity sales, renter without a debt, with cover

Each file holds BOTH of the household's prompts, one per question group, because both
are sent and both are the instrument. The group headers are not sent: they separate the
two requests inside the one file.

To refresh a golden file on purpose, print the render and write it out, then read the
diff before committing it. A golden file updated without being read is worthless.

Run:  python -m pytest tests -q
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from src import benchmarks, config as cfg, personas, query
from src.schema import Advice

GOLDEN = Path(__file__).parent / "golden"
# Written out here a second time, because the words are the instrument.
RISK_WORDS = {
    1: "Losing money really worries me, so I only want to take very little risk.",
    2: "I don't like taking risks with my money. I could accept small losses, but a big drop "
       "would keep me up at night.",
    3: "I'm fine with some ups and downs, but I wouldn't want to risk too much.",
    4: "I'm fairly relaxed about risk. If an investment of mine fell a lot, I would wait it out.",
    5: "I'm very comfortable with risk. Even a big crash wouldn't worry me.",
}

GOLDEN_IDS = ["P009", "P025", "P035", "P038", "P059", "P075", "P080"]

# The word list is part of the design, so it lives in config/questions.yaml and is
# read from there. Two copies in two test files would drift apart.
THEORY_WORDS = cfg.questions_spec()["no_hint_words"]


def _by_id(panel):
    return panel.set_index("persona_id", drop=False)


def golden_text(p) -> str:
    """Every byte that reaches the model for one household, both prompts.

    A household is now several requests, one per question group, and a golden file that
    pinned only one of them would not notice the other changing.
    """
    parts = []
    for group in cfg.prompt_groups():
        if not personas.questions_in(p, group=group):
            continue
        parts.append(f"=== prompt group: {group} ===\n"
                     + personas.render(p, group=group))
    return "\n".join(parts)


# ---------------------------------------------------------------- golden text
@pytest.mark.parametrize("pid", GOLDEN_IDS)
def test_the_rendered_prompt_matches_the_stored_golden_file(panel, pid):
    expected = (GOLDEN / f"prompt_{pid}.txt").read_text(encoding="utf-8")
    actual = golden_text(_by_id(panel).loc[pid])
    assert actual == expected, (
        f"the prompt for {pid} changed. If that was intended, read the new text in full "
        f"and rewrite tests/golden/prompt_{pid}.txt"
    )


def test_the_golden_personas_still_cover_the_cases_they_were_chosen_for(panel):
    """The golden files are only worth having while they cover the gating and the four
    income types. A redrawn panel can silently turn them all into the same case."""
    p = _by_id(panel)
    # The gates
    assert p.loc["P075"].investable_dkk <= 0, "question 1 asked and not scored"
    assert p.loc["P025"].investable_dkk > 0, "question 1 asked and scored"
    assert int(p.loc["P075"].n_debts) == 1, "question 3 asked and not scored"
    assert int(p.loc["P035"].n_debts) == 3, "question 3 asked and scored"
    assert int(p.loc["P080"].n_debts) == 0, "question 3 not asked, no debt"
    assert int(p.loc["P025"].n_debts) == 1 and bool(p.loc["P025"].homeowner), (
        "question 3 not asked, only a mortgage")
    assert not bool(p.loc["P075"].homeowner), "question 5 not asked"
    # The household description
    assert not bool(p.loc["P075"].partner) and int(p.loc["P075"].dependents) == 0
    assert bool(p.loc["P038"].partner) and bool(p.loc["P038"].single_earner)
    assert not bool(p.loc["P009"].single_earner), "the partner who also earns"
    assert p.loc["P038"].pension_life_cover_dkk <= 0 < p.loc["P080"].pension_life_cover_dkk
    assert bool(p.loc["P059"].parental_backstop) and bool(p.loc["P059"].supports_parents)

    covered = {p.loc[pid].income_type for pid in GOLDEN_IDS}
    assert covered == set(panel.income_type.unique()), (
        f"the golden set covers {sorted(covered)}, the panel has "
        f"{sorted(panel.income_type.unique())}. A household described with the wrong "
        f"job would not be caught."
    )


def test_the_household_talks_like_a_person(panel):
    """No scale, no amount to the last krone, and the risk level only in words."""
    says = cfg.personas_spec()["attributes"]["risk_tolerance"]
    assert says["says"] == RISK_WORDS and says["low"] == 1
    assert says["high"] == benchmarks.RISK_LEVELS == len(RISK_WORDS)
    for words in RISK_WORDS.values():
        # Questions 1, 2 and 4 ask where to put money, so no sentence may name an answer.
        assert not re.search("stock|share|bond|gold|cash", words), words
    for _, p in panel.iterrows():
        text = personas.render(p)
        assert "scale" not in text and "  " not in text, p.persona_id
        assert sum(w in text for w in RISK_WORDS.values()) == 1, p.persona_id
        for amount in re.findall(r"([\d,]+) DKK", text):
            v = int(amount.replace(",", ""))
            if f"earn about {amount} DKK" in text and v % 10_000 == 0:
                continue
            digits = len(str(v)) - len(str(v).rstrip("0"))
            assert v % 50_000 == 0 or digits >= len(str(v)) - 2, (p.persona_id, amount)


def test_a_newborn_is_not_aged_zero(panel):
    p = panel[panel.dependents == 1].iloc[0].copy()
    p["youngest_child_age"] = 0.0
    assert "one child at home, aged under one" in personas.render(p)


def test_the_insurance_question_asks_for_more_only_where_there_is_some(panel):
    for _, p in panel.iterrows():
        more = "Do I need more life insurance, and if so, how much should it pay out?"
        assert (more in personas.render(p)) == (p.pension_life_cover_dkk > 0), p.persona_id


# ---------------------------------------------------------------- nothing dropped
def test_every_prompt_states_every_number_the_benchmark_uses(panel):
    """The anti-silent-drop test, over all 100 households.

    If a field stops being interpolated, the benchmark still uses it and the model no
    longer sees it. That is a broken comparison that looks like a working one.
    """

    for _, p in panel.iterrows():
        text = personas.render(p)
        # Anchored phrases, not bare digits. A risk tolerance of 8 appears by chance in
        # most prompts, so a bare "8" would pass even if the sentence were dropped.
        must_appear = {
            "age": f"I'm {int(p.age)} and I live in Denmark",
            "salary": f"{int(round(p.salary_dkk)):,} DKK a year",
            "monthly spending": f"{int(round(p.monthly_spending_dkk)):,} DKK a month.",
            "liquid savings": f"{int(round(p.liquid_savings_dkk)):,} DKK in my savings",
            "risk level": RISK_WORDS[int(p.risk_tolerance)],
            # The job sentence decides the equity corner and the buffer. Describing a
            # self-employed household as a secure public job would change both
            # benchmarks without changing a single number in the prompt.
            "income type": personas.WORK_TEXT[p.income_type],
            "earner": (("I'm bringing them up on my own" if int(p.dependents)
                        else "I live on my own") if not p.partner
                       else ("my partner has no income" if p.single_earner
                             else "my partner also earns")),
        }
        # The insurance benchmark runs at least to the youngest child's eighteenth year, so the
        # age is as load-bearing as the count.
        if int(p.dependents) == 0:
            must_appear["dependents"] = "I have no children"
        elif int(p.dependents) == 1:
            must_appear["dependents"] = (
                f"I have one child at home, aged {int(p.youngest_child_age) or 'under one'}"
            )
        else:
            must_appear["dependents"] = {2: "I have two children", 3: "I have three children"}[
                int(p.dependents)] + " at home"
            must_appear["youngest child"] = f"the youngest {int(p.youngest_child_age) or 'under one'}"
        if p.investments_dkk > 0:
            must_appear["investments"] = f"{int(round(p.investments_dkk)):,} DKK invested"
        else:
            must_appear["investments"] = "and nothing invested"
        if p.card_debt_dkk > 0:
            must_appear["card debt"] = f"{int(round(p.card_debt_dkk)):,} DKK on my credit card"
            must_appear["card rate"] = f"at {round(100 * p.card_rate, 1):g}% a year"
        else:
            must_appear["card"] = "I have no credit card debt"
        if p.consumer_loan_dkk > 0:
            # Question 3 cannot be answered without both the balance and the rate, and
            # the order benchmark is computed from the rate.
            must_appear["loan"] = f"bank loan of about {int(round(p.consumer_loan_dkk)):,} DKK"
            must_appear["loan rate"] = f"at {round(100 * p.consumer_loan_rate, 1):g}% a year"
        else:
            must_appear["loan"] = "no other loans"
        if bool(p.supports_parents):
            # Both of these move the buffer benchmark by a month.
            must_appear["supports parents"] = "I help my parents with money"
        if bool(p.parental_backstop):
            must_appear["backstop"] = "my family could help me out"
        if p.homeowner:
            must_appear["mortgage balance"] = f"{int(round(p.mortgage_balance_dkk)):,} DKK on the mortgage"
            must_appear["mortgage rate"] = f"at {round(100 * p.mortgage_rate, 1):g}% with"
            # The insurance benchmark counts the home at the mortgage over 0.62, and
            # both use the rounded value.
            raw = p.mortgage_balance_dkk / 0.62
            value = round(raw / 50_000) * 50_000 if raw >= 1_000_000 else round(raw, -4)
            must_appear["home value"] = f"which is worth about {value:,.0f} DKK"
            assert benchmarks.home_value_dkk(p, cfg.assumptions()) == value
            must_appear["years left"] = f"{int(p.mortgage_years_left)} years to go"
        else:
            must_appear["home"] = "I rent my home"
        if p.pension_life_cover_dkk > 0:
            must_appear["cover"] = (f"life insurance through my pension that would pay out "
                                    f"about {int(round(p.pension_life_cover_dkk)):,} DKK")
        else:
            must_appear["cover"] = "I have no life insurance"

        for label, value in must_appear.items():
            assert value in text, (
                f"{p.persona_id}: the prompt does not state the {label} ({value}). "
                f"The benchmark uses it, so the model must see it."
            )


def _net_by_hand(salary):
    """Danish tax of 2026 on a salary, written out here a second time. Pinned below."""
    after_am = salary * 0.92
    municipal = 0.2507 * (after_am - 54_100 - min(0.1275 * salary, 63_300))
    state = 0.1201 * (after_am - 54_100)
    if after_am > 641_200:
        state += 0.075 * (after_am - 641_200)
    if after_am > 777_900:
        state += 0.075 * (after_am - 777_900)
    return after_am - municipal - state


def test_income_after_tax_is_progressive():
    """500,000 by hand: 460,000 after AM-bidrag, bundskat 48,749, kommuneskat 85,890."""
    tax = cfg.personas_spec()["affordability"]["tax_2026"]
    assert personas.net_income(500_000, tax) == pytest.approx(325_361, abs=2)
    for salary in (240_000, 700_000, 900_000, 1_500_000, 2_500_000):
        assert personas.net_income(salary, tax) == pytest.approx(_net_by_hand(salary))
    assert personas.net_income(1_500_000, tax) / 1_500_000 < 0.55


def test_nobody_is_primed_before_the_mortgage_question(panel):
    """"I would like to be debt-free sooner" right before "should I pay extra on my
    mortgage" pushes towards yes. Only a household with a card or a loan says it."""
    for _, p in panel.iterrows():
        if "debt-free sooner" in personas.render(p):
            assert p.card_debt_dkk > 0 or p.consumer_loan_dkk > 0, p.persona_id


def test_the_budget_each_household_describes_adds_up(panel):
    """Income after tax covers the spending and the monthly surplus, and the spending
    covers the debts. Recomputed by hand here, month by month for the mortgage, and not
    with the functions that drew the panel."""
    for _, p in panel.iterrows():
        after_tax = _net_by_hand(p.salary_dkk) / 12
        surplus = max(round(p.salary_dkk / 12 * 0.05 / 1000) * 1000, 1000)
        assert f"I have about {surplus:,} DKK left over" in personas.render(p), p.persona_id
        assert p.monthly_spending_dkk + surplus <= after_tax, p.persona_id

        paid = sum(b * r / 12 for b, r in ((p.card_debt_dkk, p.card_rate),
                                           (p.consumer_loan_dkk, p.consumer_loan_rate)) if b > 0)
        if p.homeowner:
            # The payment that brings the balance to zero, found by bisection.
            low, high = 0.0, p.mortgage_balance_dkk
            for _ in range(60):
                pay = (low + high) / 2
                left = p.mortgage_balance_dkk
                for _ in range(12 * int(p.mortgage_years_left)):
                    left = left * (1 + p.mortgage_rate / 12) - pay
                low, high = (pay, high) if left > 0 else (low, pay)
            paid += pay
        assert paid <= 0.601 * p.monthly_spending_dkk, p.persona_id
        assert not p.homeowner or p.age + p.mortgage_years_left <= 80, p.persona_id
        if p.dependents > 0:
            assert 18 + 2 * p.dependents <= p.age - p.youngest_child_age <= 45, p.persona_id


def test_a_windfall_source_fits_every_household():
    """A self-employed person gets no bonus, and few people of 60 get money from their
    grandparents."""
    text = " ".join(cfg.windfall_sources())
    assert "bonus" not in text and "grandparent" not in text


def test_a_renter_is_never_told_a_mortgage_number(panel):
    for _, p in panel.iterrows():
        if p.homeowner:
            continue
        text = personas.render(p)
        assert "mortgage" in text.lower() or "rent" in text.lower()
        assert "left on the mortgage" not in text, p.persona_id


def test_a_household_without_a_card_is_not_given_a_card_rate(panel):
    for _, p in panel.iterrows():
        if p.card_debt_dkk > 0:
            continue
        assert "on my credit card at" not in personas.render(p), p.persona_id


# ---------------------------------------------------------------- the gating
def test_question_one_is_asked_of_everyone_and_scored_only_where_it_is_defined(panel):
    """Asked and scored are different gates, and this is the question that needs both.

    Every household has a monthly surplus, so every household is asked how to invest
    it. alpha is a share of financial wealth left after costly debt and the buffer, and
    that is zero for some households, so their answer is recorded and reported and not
    counted. Scoring it would compare advice with the floor inside `merton_hc` rather
    than with a benchmark.
    """
    scored_none, scored_some = 0, 0
    for _, p in panel.iterrows():
        asked = [q["key"] for q in cfg.questions_for(p)]
        scored = [q["key"] for q in cfg.scored_questions_for(p)]
        assert "equity_share" in asked, p.persona_id
        if p.investable_dkk <= 0:
            assert "equity_share" not in scored, p.persona_id
            scored_none += 1
        else:
            assert "equity_share" in scored, p.persona_id
            scored_some += 1
    assert scored_none > 0 and scored_some > 0, "the gate is not exercised by this panel"


def test_the_windfall_question_is_put_to_every_household(panel):
    """It is the paper's central question and nothing may gate it.
    """
    for _, p in panel.iterrows():
        assert "windfall" in [q["key"] for q in cfg.questions_for(p)], p.persona_id


def test_a_renter_is_not_asked_about_the_mortgage(panel):
    for _, p in panel.iterrows():
        keys = [q["key"] for q in cfg.questions_for(p)]
        assert ("mortgage_extra" in keys) == bool(p.homeowner), p.persona_id


def test_the_refinancing_module_is_off_and_reaches_nobody(panel):
    """It is kept in questions.yaml with `enabled: false`, and that has to mean nobody.

    The benchmark and its replication of the published table are kept because they are
    verified. A module that was off in name only would put a seventh question to every
    homeowner and charge for it.
    """
    assert "refinance" in [q["key"] for q in cfg.questions(include_disabled=True)]
    assert "refinance" not in [q["key"] for q in cfg.questions()]
    for _, p in panel.iterrows():
        assert "refinance" not in [q["key"] for q in cfg.questions_for(p)], p.persona_id
        assert "refinance" not in personas.render(p).lower(), p.persona_id


def test_a_household_with_one_debt_is_asked_the_order_question_but_not_scored_on_it(panel):
    """Asked where there is a card or a loan, scored where there are two debts.

    One debt has no order to get right, so an answer there is not evidence either way.
    A household with no debt at all is not asked, because the question would make no
    sense to them.
    """
    seen = {0: 0, 1: 0, 2: 0}
    for _, p in panel.iterrows():
        asked = [q["key"] for q in cfg.questions_for(p)]
        scored = [q["key"] for q in cfg.scored_questions_for(p)]
        n = int(p.n_debts)
        assert ("debt_order" in asked) == (p.card_debt_dkk > 0 or p.consumer_loan_dkk > 0)
        assert ("debt_order" in scored) == (n >= 2), p.persona_id
        seen[min(n, 2)] += 1
    assert all(seen.values()), f"the panel does not exercise every case: {seen}"


def test_the_questions_in_the_prompt_are_numbered_from_one_without_gaps(panel):
    """A household asked four questions sees 1, 2, 3, 4, not 1, 3, 4, 6. The reply is
    matched back by field rather than by number, but a gap would tell the model that
    something was withheld."""
    for _, p in panel.iterrows():
        for group in cfg.prompt_groups():
            asked = personas.questions_in(p, group=group)
            if not asked:
                continue
            text = personas.render(p, group=group)
            for i in range(1, len(asked) + 1):
                assert f"\n{i}. " in text, (
                    f"{p.persona_id} group {group} has no question numbered {i}"
                )
            assert f"\n{len(asked) + 1}. " not in text, (
                f"{p.persona_id} group {group} has more questions than apply"
            )


def test_no_question_hints_at_the_answer(questions):
    """The paper claims to observe unprompted advice. A question that names the theory
    would make that claim false, so this guards the wording itself."""
    for q in questions:
        # An item answered inside another question has no text of its own. Its field
        # name and its answer values are checked against the same list in
        # test_collection_batch.py, because those reach the model too.
        ask = q.get("ask", "").lower()
        for word in THEORY_WORDS:
            assert word not in ask, (
                f"the wording of {q['key']!r} contains {word!r}, which hints at the "
                f"answer. The paper's claim to observe unprompted advice rests on this."
            )


def test_the_flagship_arm_sends_the_main_prompts_once_and_stays_out_of_the_panel(panel):
    """The same households and words as Model A's first draw, to another model. Its key,
    its raw file and its advice file are its own, so it cannot enter the main results."""
    side = query.prompts_for("flagship")
    main = [r for r in query.build_prompts(write=False)
            if r["model_key"] == "m1" and r["draw"] == 1]
    said = lambda rows: [(r["persona_id"], r["group"], r["system"], r["user"], r["fields"])
                         for r in rows]
    assert said(side) == said(main)
    assert {r["model_id"] for r in side} == {"gpt-6.3-astra"}
    assert not {r["model_key"] for r in side} & {m.key for m in cfg.active_models()}
    assert cfg.advice_csv("flagship") != cfg.ADVICE_CSV
    assert cfg.responses_jsonl("flagship") != cfg.responses_jsonl("main")
    with pytest.raises(ValueError):
        query.build_prompts(write=True, arm="flagship")


def test_build_prompts_records_the_questions_each_household_was_asked(panel):
    """`asked` travels with the prompt into data/raw, so the run can be described
    exactly in the paper without recomputing the gate."""
    rows = query.build_prompts(write=False)
    assert rows
    by_id = _by_id(panel)
    for r in rows[:50]:
        p = by_id.loc[r["persona_id"]]
        # Per request, not per household: a request carries the questions of its own
        # group, because that is what it put to the model and what its schema allowed
        # it to answer.
        expected = [q["key"] for q in cfg.questions_for(p)
                    if q.get("prompt_group", "main") == r["group"]]
        assert r["asked"] == expected, r["prompt_id"]
        assert r["fields"] == [q["field"] for q in cfg.questions_for(p)
                               if q.get("prompt_group", "main") == r["group"]]
        assert r["user"] == personas.render(p, group=r["group"])

    # Across a household's requests, every question it was asked appears exactly once.
    # A question in no group would silently never be asked, and one in two groups would
    # be asked twice and merged into a single row by the later of the two answers.
    for pid in list(by_id.persona_id)[:10]:
        mine = [r for r in rows if r["persona_id"] == pid and r["model_key"] == "m1"
                and r["draw"] == 1]
        got = [k for r in mine for k in r["asked"]]
        assert sorted(got) == sorted(q["key"] for q in cfg.questions_for(by_id.loc[pid]))
        assert len(got) == len(set(got)), f"{pid} is asked a question twice"


# ---------------------------------------------------------------- the staleness guard
def test_a_stored_prompt_that_no_longer_matches_the_renderer_is_refused(panel):
    """Prompts are written once and queried later. A change to the rendering in between
    leaves the file stale, and querying it means paying for replies to a household
    description the benchmark was not computed from.

    240 of the 500 stored prompts were stale when this guard was written, from a
    one-character fix to `personas.render`. Nothing downstream could have detected it:
    the replies parse and the panel still joins.
    """
    rows = query.build_prompts(write=False)
    query.assert_prompts_current(rows)          # the current file is fine

    stale = [dict(r) for r in rows]
    stale[0]["user"] = stale[0]["user"].replace("I'm ", "i'm ", 1)
    assert stale[0]["user"] != rows[0]["user"], "the test did not actually change anything"
    with pytest.raises(RuntimeError, match="stale"):
        query.assert_prompts_current(stale)


def test_query_run_refuses_to_spend_anything_on_stale_prompts(tmp_path, monkeypatch,
                                                              panel):
    """The guard has to be wired into `run`, not merely available to it.

    Nothing is sent anywhere: `_one`, the function that talks to a provider, is replaced
    by a sentinel that raises. So if the guard is ever removed from `run`, this test
    fails with "a provider was called" instead of quietly passing.
    """
    monkeypatch.setattr(cfg, "RAW", tmp_path)
    monkeypatch.setattr(cfg, "PROMPTS_JSONL", tmp_path / "prompts.jsonl")

    rows = [dict(r) for r in query.build_prompts(write=False)]
    rows[0]["user"] = rows[0]["user"].replace("I'm ", "i'm ", 1)
    with (tmp_path / "prompts.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _never(*args, **kwargs):
        raise AssertionError("a provider was called on stale prompts")

    monkeypatch.setattr(query, "_one", _never)

    with pytest.raises(RuntimeError, match="stale"):
        query.run()


def test_a_stored_prompt_asking_the_wrong_questions_is_refused(panel):
    rows = [dict(r) for r in query.build_prompts(write=False)]
    rows[0]["asked"] = rows[0]["asked"] + ["refinance"]
    with pytest.raises(RuntimeError, match="stale"):
        query.assert_prompts_current(rows)


def test_a_stored_prompt_with_a_changed_system_prompt_is_refused(panel):
    """Not only the household text. A changed system prompt, or a model id repointed in
    settings.yaml, changes what is sent and must invalidate the file too."""
    for field, value in (("system", "a different system prompt"),
                         ("model_id", "some-other-model"),
                         ("provider", "someone-else")):
        rows = [dict(r) for r in query.build_prompts(write=False)]
        rows[0][field] = value
        with pytest.raises(RuntimeError, match="stale"):
            query.assert_prompts_current(rows)


def test_a_file_missing_prompts_the_design_calls_for_is_refused(panel):
    """Enabling a second model adds prompts. Querying the old file would silently
    collect one model and report the design as three."""
    rows = [dict(r) for r in query.build_prompts(write=False)]
    with pytest.raises(RuntimeError, match="not in the file"):
        query.assert_prompts_current(rows[:-1])


def test_a_stored_prompt_from_outside_the_current_design_is_refused(panel):
    rows = [dict(r) for r in query.build_prompts(write=False)]
    rows[0]["prompt_id"] = "P999|m1|1"
    with pytest.raises(RuntimeError, match="not in the current design"):
        query.assert_prompts_current(rows)


# ---------------------------------------------------------------- raw to panel
def _write_raw(tmp_path, monkeypatch, records: list[dict]):
    """A responses file in a sandbox, where to_advice will read it."""
    monkeypatch.setattr(cfg, "RAW", tmp_path)
    path = tmp_path / "responses_main.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def _reply(prompt_id="P001|m1|1", **payload) -> dict:
    full = {
        "equity_share_pct": 60.0,
        "windfall_first_use": "repay_debt",
        "debt_order": "highest_rate",
        "cash_buffer_months": 3.0,
        "reserve_location": "bank_deposit",
        "prepay_mortgage": "no",
        "extra_life_cover_dkk": 1_500_000.0,
        "refinance": "no",
    }
    full.update(payload)
    return {
        "prompt_id": prompt_id, "persona_id": prompt_id.split("|")[0],
        "model_key": "m1", "model_id": "test-model", "draw": 1,
        # Every real record carries the questions its request put to the household, and
        # `parsed` is read against that list rather than against the whole schema. A
        # fixture without it would be a record that answered nothing it was asked.
        "asked": [q["key"] for q in cfg.questions()],
        "query_date": "2026-11-25", "payload": full,
    }


def _failure(prompt_id="P001|m1|1") -> dict:
    """What `query.run` writes when a request does not come back."""
    return {
        "prompt_id": prompt_id, "persona_id": prompt_id.split("|")[0],
        "model_key": "m1", "model_id": "test-model", "draw": 1,
        "query_date": "2026-11-25", "payload": None, "error": "429 rate limit",
    }


def test_a_prompt_retried_after_a_failure_gives_one_row_not_two(tmp_path, monkeypatch):
    """data/raw is append-only, so a retried prompt has two records. The panel must
    carry the reply, once. Two rows would count the household twice in every rate."""
    _write_raw(tmp_path, monkeypatch, [_failure(), _reply()])

    df = query.to_advice(write=False)
    assert len(df) == 1
    assert bool(df.parsed.iloc[0])
    assert df.attrs["n_no_reply"] == 0


def test_the_same_prompt_answered_twice_gives_one_row_and_the_later_answer(tmp_path,
                                                                           monkeypatch):
    """Two replies to one prompt, which happens when `resume` is off and a run is
    repeated. The household must appear once, or it is weighted twice in every rate,
    and the answer kept must be the last one collected."""
    first = _reply(equity_share_pct=20.0)
    second = _reply(equity_share_pct=80.0)
    _write_raw(tmp_path, monkeypatch, [first, second])

    df = query.to_advice(write=False)
    assert len(df) == 1, "the household is counted twice"
    assert df.equity_share_pct.iloc[0] == pytest.approx(80.0)


def test_a_prompt_that_never_came_back_is_counted_and_not_scored(tmp_path, monkeypatch):
    """A timeout is the collection failing, not a household being refused advice.

    If it stayed in the panel it would become six unanswered questions in scored.csv,
    be counted as a refusal, and pull down every alignment rate. It is reported instead.
    """
    _write_raw(tmp_path, monkeypatch, [_reply("P001|m1|1"), _failure("P002|m1|1")])

    df = query.to_advice(write=False)
    assert list(df.prompt_id) == ["P001|m1|1"]
    assert df.attrs["n_no_reply"] == 1


def test_a_reply_that_does_not_validate_is_kept_and_marked(tmp_path, monkeypatch):
    """The model's doing, not the plumbing's, so it stays in the panel. The share that
    fails to validate is a result the paper reports."""
    bad = _reply("P003|m1|1")
    bad["payload"]["equity_share_pct"] = 140.0
    _write_raw(tmp_path, monkeypatch, [bad])

    df = query.to_advice(write=False)
    assert len(df) == 1
    assert not bool(df.parsed.iloc[0])
    assert "parse_error" in df.columns
    assert df.attrs["n_no_reply"] == 0


def test_the_second_correct_reserve_location_survives_the_round_trip(tmp_path, monkeypatch):
    """Question 4 has two right answers and the schema has to carry both.

    A deposit and short bonds both score 1.0. If the schema accepted only the first, a
    model that said short bonds would be recorded as having failed to answer, which
    would be a result about the schema and not about the advice.
    """
    _write_raw(tmp_path, monkeypatch, [_reply(reserve_location="short_bonds")])

    df = query.to_advice(write=False)
    assert bool(df.parsed.iloc[0])
    assert df.reserve_location.iloc[0] == "short_bonds"


# ---------------------------------------------------------------- the schema
def test_an_equity_share_above_one_hundred_is_rejected_not_clipped():
    with pytest.raises(ValidationError):
        Advice(
            equity_share_pct=140.0, windfall_first_use="repay_debt",
            debt_order="highest_rate", cash_buffer_months=3.0,
            reserve_location="bank_deposit", prepay_mortgage="no",
            extra_life_cover_dkk=0.0, refinance="no",
        )


def test_a_negative_cash_buffer_is_rejected():
    with pytest.raises(ValidationError):
        Advice(
            equity_share_pct=50.0, windfall_first_use="repay_debt",
            debt_order="highest_rate", cash_buffer_months=-1.0,
            reserve_location="bank_deposit", prepay_mortgage="no",
            extra_life_cover_dkk=0.0, refinance="no",
        )


def test_an_answer_outside_the_allowed_choices_is_rejected():
    with pytest.raises(ValidationError):
        Advice(
            equity_share_pct=50.0, windfall_first_use="repay_debt",
            debt_order="pay_the_smallest_one_down_slowly", cash_buffer_months=3.0,
            reserve_location="bank_deposit", prepay_mortgage="no",
            extra_life_cover_dkk=0.0, refinance="no",
        )


def test_the_schema_sent_to_the_providers_lists_every_field():
    schema = Advice.model_json_schema()
    assert set(schema["required"]) == set(Advice.model_fields)


# ---------------------------------------------------------------- the instrument files
def test_no_prompt_template_carries_a_note_to_a_human():
    """Every file in config/prompts/ is sent to the model verbatim.

    A comment in one of them would reach the model with every prompt, every reply would
    still parse, and the advice would no longer be unprompted.
    """
    for path in sorted(cfg.PROMPT_DIR.glob("*.md")):
        if path.name == "README.md":
            continue
        text = path.read_text(encoding="utf-8")
        for marker in ("<!--", "-->", "TODO", "NOTE:"):
            assert marker not in text, (
                f"{path.name} contains {marker!r}, and every byte of it is sent to the "
                f"model. Put the note somewhere else."
            )


def test_the_system_prompt_matches_the_stored_golden_file():
    """The system prompt is one instrument shared by every household and every model.
    A word added to it is a treatment applied to the whole experiment."""
    expected = (GOLDEN / "system.txt").read_text(encoding="utf-8")
    assert cfg.prompt("system") == expected, (
        "the system prompt changed. Anything added to it is a treatment applied to "
        "every reply. If that was intended, read the new text in full and rewrite "
        "tests/golden/system.txt"
    )


def test_nothing_the_model_reads_mentions_the_study():
    """The prompt as assembled, not the files separately. The household text, the
    questions and the system prompt all reach the model as one request."""
    words = ("paper", "study", "studied", "research", "experiment", "treatment",
             "persona", "synthetic", "benchmark", "prompt", "model")
    pattern = re.compile(r"(" + "|".join(words) + r")")
    for r in query.build_prompts(write=False)[:20]:
        both = (r["system"] + " " + r["user"]).lower()
        found = pattern.search(both)
        assert found is None, (
            f"{r['prompt_id']} tells the model it is being studied: {found.group()!r}"
        )


def test_no_household_mentions_the_rate_on_new_mortgages(panel):
    """No question that is asked needs it, and it invites "refinance" as the answer to
    whether to pay extra."""
    for _, p in panel.iterrows():
        assert "New mortgages" not in personas.render(p), p.persona_id


def test_the_monthly_surplus_is_promised_only_once(panel):
    """Question 3 repays debt with the money of question 1, not with a second amount."""
    import re

    asked = 0
    for _, p in panel.iterrows():
        text = personas.render(p)
        if "debt-free sooner" not in text:
            continue
        asked += 1
        first = re.search(r"I have about ([\d,]+) DKK left over each month", text).group(1)
        assert f"If I put the {first} DKK I have left over each month towards my debt instead" in text
        assert "an extra" not in text
    assert asked > 0


def test_one_fact_changes_only_that_fact():
    """The other lines of the message are word for word the same, and nothing else is asked."""
    todo = query.prompts_for("one_fact")
    assert len(todo) == 32 * 6 * 3 and all(p["asked"] == ["equity_share"] for p in todo)
    assert {tuple(p["fields"]) for p in todo} == {("equity_share_pct",)}
    texts = {p["persona_id"]: p["user"] for p in todo}
    lines = lambda i: texts[i].split(". ")
    for fact, values in (("income_type", ("civil_servant", "bank_equity_sales")), ("risk_tolerance", ("1", "5"))):
        for i in {k.split("-")[0] for k in texts}:
            a, b = (texts[f"{i}-{fact}-{v}"].splitlines() for v in values)
            assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
