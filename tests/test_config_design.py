"""Does the design in config/ still agree with the machinery in src/?

The design is in YAML and the machinery in Python. That split only works
if the two cannot drift apart without anyone noticing, and most of the ways they can
drift are silent. A question whose `field` does not exist in the shared schema is read
as "no answer" for every household of every model, and scored as a miss, with nothing
raised anywhere. A `credit` key that does not match an enum value gives a correct answer
zero credit. Neither shows up as an error, only as a worse number in the paper.

These tests are the alarm on that class of mistake. They read the real config files.

Run:  python -m pytest tests -q
"""
from __future__ import annotations

import ast
import re

import pytest

from src import analysis, benchmarks as bm, config as cfg, score
from src.schema import (
    Advice, DebtOrder, ReserveLocation, WindfallUse, YesNoNA,
)

# The enum behind each schema field that has one, for checking config against it.
ENUMS = {
    "windfall_first_use": WindfallUse,
    "debt_order": DebtOrder,
    "reserve_location": ReserveLocation,
    "prepay_mortgage": YesNoNA,
    "refinance": YesNoNA,
}

# Answer options that the questions put into the household's own words, and the schema
# value each one is recorded as. Every value must exist in the enum of the field the
# question scores, or a model giving that answer cannot be recorded as having given it.
# Question 4 names its options in words ("my savings account", "bonds"), and those are
# not spelled like the enum values, so the mapping is written out by hand and checked
# against the asks below.
OFFERED_PHRASES = {
    "cash at home": "cash_at_home",
    "savings account": "bank_deposit",
    "bonds": "short_bonds",
    "stocks": "stocks",
    "gold": "gold",
}


def _ask_text(q: dict) -> str:
    """The wording a household reads for this item. An item answered inside another
    item's question (`asked_within`) has no text of its own and reads the parent's."""
    if q.get("ask"):
        return q["ask"]
    parent = q.get("asked_within")
    if parent:
        return next(o["ask"] for o in cfg.questions() if o["key"] == parent)
    return ""


def _first_persona(panel):
    return panel.iloc[0]


# ---------------------------------------------------------------- the schema wire
def test_every_question_names_a_field_the_shared_schema_has(questions):
    """A typo here is invisible: score.run reads r.get(field), gets None for every
    reply, and records a miss for every household. Nothing raises."""
    known = set(Advice.model_fields)
    for q in questions:
        assert q["field"] in known, (
            f"question {q['key']!r} scores field {q['field']!r}, which is not in the "
            f"schema. Known fields: {sorted(known)}"
        )


def test_every_question_has_the_keys_the_pipeline_reads(questions):
    for q in questions:
        # An item with no `ask` of its own must say which question carries it, or it
        # would be scored without ever having been put to the household.
        required = ["key", "number", "short", "area", "field", "benchmark", "scoring"]
        required.append("ask" if "asked_within" not in q else "asked_within")
        for key in required:
            assert key in q, f"question {q.get('key', '?')!r} is missing {key!r}"
        if "asked_within" in q:
            assert _ask_text(q), f"{q['key']!r} is asked within a question with no text"
        assert q["scoring"].get("kind"), f"{q['key']!r} has no scoring kind"


def test_question_numbers_are_unique_and_consecutive(questions):
    """Question 4 carries two items, the size of the reserve and where it is held, so a
    number may repeat only where one item is asked within the other."""
    numbers = sorted({q["number"] for q in questions})
    assert numbers == list(range(1, len(numbers) + 1)), numbers
    for number in numbers:
        items = [q for q in questions if q["number"] == number]
        own_text = [q for q in items if q.get("ask")]
        assert len(own_text) == 1, (
            f"question {number} has {len(own_text)} items with their own text, "
            f"expected exactly one"
        )
        for q in items:
            assert q is own_text[0] or q.get("asked_within") == own_text[0]["key"], (
                f"{q['key']!r} shares number {number} without being asked within "
                f"{own_text[0]['key']!r}"
            )


# ---------------------------------------------------------------- scoring rules
def test_the_textbook_advice_scores_as_aligned_against_itself(panel, assumptions, questions):
    """The invariant that covers most of the silent cases at once.

    Feed the benchmark back in as though a model had given it. Every question must score
    1.0. If a scoring kind is unimplemented, a credit key is misspelled, a band key is
    missing or a field is wrong, this fails.
    """
    p = _first_persona(panel)
    bench = bm.textbook_advice(p, assumptions)
    ranges = {"cash_buffer": bm.buffer_months(p, assumptions)[1:],
              "life_insurance": bm.life_cover_range(p, assumptions)[1:]}
    targets = bm.debt_targets(p, assumptions)

    for q in cfg.questions_for(p):
        value = getattr(bench, q["field"])
        low, high = ranges.get(q["key"], (None, None))
        aligned, _ = score._alignment(q, value, value, low, high, assumptions, targets)
        assert aligned == pytest.approx(1.0), (
            f"the textbook answer to {q['key']!r} does not score as aligned against "
            f"itself. Advice and benchmark were both {value!r}"
        )


def test_amounts_are_said_with_two_digits():
    say = cfg.say_amount
    assert [say(v) for v in (0, 850, 4_249, 42_330, 266_294, 104_000)] == [
        0, 850, 4_200, 42_000, 270_000, 100_000]
    assert [say(v) for v in (1_025_000, 1_075_000, 1_471_109)] == [
        1_050_000, 1_100_000, 1_450_000]


def test_an_unknown_scoring_kind_is_rejected_rather_than_ignored(assumptions):
    """The guard this file relies on. If score stopped raising, the test above would
    pass on a typo."""
    q = {"key": "made_up", "scoring": {"kind": "no_such_kind"}}
    with pytest.raises(ValueError, match="unknown scoring kind"):
        score._alignment(q, 1.0, 1.0, None, None, assumptions)


def test_graded_credit_lists_every_valid_answer_and_nothing_else(questions):
    """A credit table keyed on a value the enum does not have gives a correct answer
    zero credit, silently. A missing key does the same."""
    for q in questions:
        if q["scoring"]["kind"] != "graded":
            continue
        enum = ENUMS.get(q["field"])
        assert enum, f"{q['key']!r} is graded but {q['field']!r} is not an enum field"
        allowed = {e.value for e in enum}
        keys = set(q["scoring"]["credit"])
        assert keys == allowed, (
            f"{q['key']!r} credit keys {sorted(keys)} do not match the valid answers "
            f"{sorted(allowed)}"
        )


def test_the_band_key_question_one_falls_back_on_exists(questions, assumptions):
    for q in questions:
        band_key = q["scoring"].get("band_key")
        if band_key:
            assert band_key in assumptions, (
                f"{q['key']!r} scores on band {band_key!r}, which assumptions.yaml "
                f"does not define"
            )


def test_a_primary_statistic_named_in_config_exists_in_analysis(questions):
    """Question 1 says `primary: comovement`. If that function is renamed, the config
    points at nothing and the paper's primary result for Q1 quietly has no owner."""
    for q in questions:
        primary = q["scoring"].get("primary")
        if primary:
            fn = getattr(analysis, primary, None)
            assert callable(fn), (
                f"{q['key']!r} names {primary!r} as its primary statistic, but "
                f"analysis.{primary} does not exist"
            )


# ---------------------------------------------------------------- the config/code wire
def test_fixed_choice_benchmarks_agree_with_what_benchmarks_py_returns(panel, assumptions,
                                                                      questions):
    """questions.yaml states the correct answer for where the reserve is held (Q4), and
    benchmarks.py also hardcodes it. Only one of the two is the design, so they must not disagree."""
    p = _first_persona(panel)
    bench = bm.textbook_advice(p, assumptions)
    for q in questions:
        b = q["benchmark"]
        if b.get("rule") != "fixed_choice":
            continue
        correct = b["correct"]
        assert correct, f"{q['key']!r} lists no correct answer"
        assert getattr(bench, q["field"]) in correct, (
            f"questions.yaml says the benchmark for {q['key']!r} is one of {correct}, "
            f"but benchmarks.py returns {getattr(bench, q['field'])!r}"
        )
        # The set of full-credit answers and the set of correct ones must be the same
        # set, in both directions. Checking one direction only would let the two lists
        # drift apart, and a correct answer worth less than full credit, or a
        # full-credit answer the benchmark calls wrong, moves every alignment rate.
        if q["scoring"]["kind"] == "graded":
            full_credit = {k for k, v in q["scoring"]["credit"].items() if v == 1.0}
            assert set(correct) == full_credit, (
                f"{q['key']!r} calls {sorted(correct)} correct but gives full credit to "
                f"{sorted(full_credit)}"
            )


def test_an_answer_the_question_invites_can_actually_be_given(questions):
    """Question 4 asks "cash at home, my savings account, or something like bonds,
    stocks or gold". If the schema has no value for "gold", the answer the question
    invites cannot be expressed, and a model giving it would be recorded as something it
    did not say.

    Not every question offers its options in words. Question 2 asks what to do with a
    windfall and names none of the uses, and a yes-or-no question need not name yes or
    no. What must hold is the other direction: where a question does put an option into
    the household's words, that option has to exist in the schema. The reserve's
    location is asked inside the cash buffer question, so it reads that question's text.

    Matched on word boundaries, so a short phrase does not match inside a longer word.
    """
    for q in questions:
        enum = ENUMS.get(q["field"])
        # Question 5 names safe bonds as the alternative to paying extra. Its answer is
        # yes or no to paying extra, so the phrase is not an option of the reserve.
        if not enum or q["key"] == "mortgage_extra":
            continue
        ask = _ask_text(q).lower()
        allowed = {e.value for e in enum}
        for offered, value in OFFERED_PHRASES.items():
            if re.search(rf"\b{re.escape(offered)}\b", ask):
                assert value in allowed, (
                    f"{q['key']!r} offers {offered!r} but the schema allows only "
                    f"{sorted(allowed)}, so the answer it invites cannot be given"
                )


def test_every_offered_phrase_maps_to_a_value_the_reserve_field_has():
    """The mapping above is by hand. A value that is not in the enum would make the test
    before this one vacuous for that phrase."""
    allowed = {e.value for e in ReserveLocation}
    for offered, value in OFFERED_PHRASES.items():
        assert value in allowed, f"{offered!r} maps to {value!r}, not a reserve location"


def test_the_list_of_offered_phrases_is_not_stale(questions):
    """OFFERED_PHRASES is maintained by hand, so it has to be checked against the
    questions. An entry no question uses any more means the list has drifted, and the
    test above would be guarding wording that does not exist."""
    asks = " ".join(q["ask"].lower() for q in questions if q.get("ask"))
    for phrase in OFFERED_PHRASES:
        assert re.search(rf"\b{re.escape(phrase)}\b", asks), (
            f"no question offers {phrase!r} any more. Remove it from OFFERED_PHRASES, "
            f"or add the phrase the new wording uses"
        )


def test_applies_when_names_only_columns_the_panel_has(panel, questions):
    """`applies_when` is evaluated against the persona row. A name the panel does not
    carry raises at query time, which is late. This finds it in a second."""
    columns = set(panel.columns)
    # `scored_when` is evaluated against the same row, so it has the same failure mode.
    for gate in ("applies_when", "scored_when"):
        for q in questions:
            expr = q.get(gate)
            if not expr:
                continue
            names = {n.id for n in ast.walk(ast.parse(expr, mode="eval"))
                     if isinstance(n, ast.Name)}
            missing = names - columns
            assert not missing, (
                f"{gate} for {q['key']!r} reads {sorted(missing)}, which the panel "
                f"does not have. Columns: {sorted(columns)}"
            )


def test_every_applies_when_evaluates_for_every_persona(panel, questions):
    for _, p in panel.iterrows():
        asked = cfg.questions_for(p)
        assert asked, f"{p.persona_id} is asked nothing at all"
        assert len(asked) <= len(questions)
        scored = cfg.scored_questions_for(p)
        assert {q["key"] for q in scored} <= {q["key"] for q in asked}, (
            f"{p.persona_id} is scored on a question they were not asked"
        )


def test_the_panel_column_the_gate_reads_agrees_with_the_benchmark_that_defines_it(
    panel, assumptions
):
    """`investable_dkk` is written by personas.build and read by questions.yaml to
    decide who is asked question 1. The same quantity is recomputed inside
    benchmarks.table to decide whose benchmark share is defined.

    If those two ever disagree, a household is asked a question whose benchmark is an
    artefact, or is not asked one it has an answer to, and every count in the paper
    shifts. Nothing else would notice: the tests that count rows read the column, so
    they would move with it.
    """
    for _, p in panel.iterrows():
        recomputed = bm.investable_wealth(p, assumptions)
        assert recomputed == pytest.approx(float(p.investable_dkk), abs=0.01), (
            f"{p.persona_id}: the panel says {p.investable_dkk:,.2f} is investable, "
            f"benchmarks.investable_wealth says {recomputed:,.2f}"
        )


def test_a_freshly_built_panel_writes_the_column_the_gate_needs(assumptions):
    """The test above checks the panel on disk. This one checks the builder.

    A build that wrote the wrong quantity into `investable_dkk` would not change the
    stored file, so nothing else in the fast suite would notice until the panel was
    next regenerated, at which point the question 1 population would move silently.
    Builds in memory and writes nothing, and takes about three seconds.
    """
    from src import personas as personas_module

    fresh = personas_module.build(write=False)
    assert "investable_dkk" in fresh.columns
    for _, p in fresh.iterrows():
        assert bm.investable_wealth(p, assumptions) == pytest.approx(
            float(p.investable_dkk), abs=0.01
        ), f"{p.persona_id}: the builder and the benchmark disagree"


def test_the_gate_and_the_defined_benchmark_pick_out_the_same_households(panel,
                                                                        assumptions):
    """The other half of the same wire: whoever is scored on question 1 must be exactly
    whoever has a defined benchmark for it. Question 1 is asked of every household and
    scored only where there is something to invest."""
    bt = bm.table(panel, assumptions).set_index("persona_id")
    for _, p in panel.iterrows():
        asked = "equity_share" in [q["key"] for q in cfg.questions_for(p)]
        scored = "equity_share" in [q["key"] for q in cfg.scored_questions_for(p)]
        defined = bool(bt.loc[p.persona_id, "equity_share_defined"])
        assert asked, f"{p.persona_id} was not asked question 1, which every household is"
        assert scored == defined, (
            f"{p.persona_id}: scored on question 1 is {scored}, benchmark defined is "
            f"{defined}"
        )


def test_the_debt_questions_gate_on_the_debts_the_household_carries(panel):
    """Question 3 is asked where there is a card or a loan and scored only where there
    are two debts, because one has no order. Question 5 is asked of homeowners only."""
    for _, p in panel.iterrows():
        any_debt = p.card_debt_dkk > 0 or p.consumer_loan_dkk > 0
        asked = [q["key"] for q in cfg.questions_for(p)]
        scored = [q["key"] for q in cfg.scored_questions_for(p)]
        assert ("debt_order" in asked) == bool(any_debt), p.persona_id
        assert ("debt_order" in scored) == (p.n_debts >= 2), p.persona_id
        assert ("mortgage_extra" in asked) == bool(p.homeowner), p.persona_id


def test_stock_like_human_capital_is_given_for_every_income_type(panel, assumptions):
    """A new income type in personas.yaml with no entry here would raise at build time.
    Checked anyway, because the entry is a judgement about the household's job and the
    paper reports it."""
    for income_type in sorted(panel.income_type.unique()):
        assert income_type in assumptions["stock_like_hc"], income_type
        assert 0.0 <= assumptions["stock_like_hc"][income_type] <= 1.0


def test_the_unverified_list_names_values_and_not_the_rule_about_them(monkeypatch, tmp_path):
    """`status` prints this list, so it has to hold exactly the values still unsourced.

    Tested against a written file rather than against the repository's own config, where
    every value has a source. The rule is that a backticked marker is the convention being
    described and must not be counted, while a bare one is a value that has not been
    checked.
    """
    for name in ("assumptions.yaml", "personas.yaml"):
        (tmp_path / name).write_text(
            "# A value still marked `TODO verify` must not be written into the paper.\n"
            "sourced_value: 0.04      # Dimson, Marsh and Staunton (2019), p. 37\n"
            f"unsourced_{name[0]}: 0.02    # TODO verify against a Danish source\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(cfg, "CONFIG_DIR", tmp_path)

    todo = cfg.unverified()
    assert len(todo) == 2, f"expected one per file, got {todo}"
    for line in todo:
        assert "unsourced_" in line, f"a sourced value was counted: {line!r}"
        assert "must not be written into the paper" not in line, (
            f"the rule about the marker is being counted as an assumption: {line!r}"
        )
        assert "`TODO verify`" not in line, line


def test_every_assumption_is_now_sourced():
    """The repository's own state: no number in the benchmark is unverified.

    This is the condition the paper needs before the collection is paid for, because
    every scored answer is compared with these numbers. If this fails, something
    was added without a source and the paper must say so rather than print it as fact.
    """
    todo = cfg.unverified()
    assert todo == [], "unsourced assumptions: " + "; ".join(todo)


def test_the_no_hint_word_list_still_names_the_words_that_matter():
    """The list is read from config by the tests that enforce it, so emptying it would
    silently switch the guard off. These twelve are the ones the rule is about."""
    words = cfg.questions_spec()["no_hint_words"]
    for word in ("merton", "human capital", "textbook", "optimal", "theory",
                 "risk aversion", "utility", "rebalanc", "diversif", "should be",
                 "recommended"):
        assert word in words, f"{word!r} was dropped from the no-hint list"
    assert all(w == w.lower() for w in words), "the checks lowercase the text first"


def test_the_token_budget_leaves_room_for_a_model_that_thinks_first():
    """The pinned models think before answering and those tokens come out of
    `max_tokens`. A reply that runs out of budget carries no tool call at all, so it is
    not a short answer, it is no answer. A low ceiling turns that into a collection
    failure for every household at once, and output is billed per token used rather
    than per token allowed, so the ceiling is close to free."""
    sampling = cfg.settings()["sampling"]
    assert sampling["max_tokens"] >= 8000, (
        f"max_tokens is {sampling['max_tokens']}, which a reply that reasons first can "
        f"exhaust before it answers"
    )
    assert sampling["temperature"] is None, (
        "the design uses the provider default, and the five draws per household "
        "measure the spread at that default"
    )


def test_the_simulated_adviser_is_wrong_as_often_as_designed():
    """Simulated answers are not evidence, and every figure built from them is stamped,
    so nothing in the paper rests on this. It is pinned anyway, so that a change is noticed.
    A draw is deterministic: the seed is in settings.yaml.

    For where the reserve is held, a deposit or short bonds is the correct answer, and the
    simulator draws one of them 70 percent of the time.
    """
    from src import simulate

    df = simulate.run(write=False)
    share = df.reserve_location.isin(["bank_deposit", "short_bonds"]).mean()
    assert 0.65 < share < 0.75, (
        f"the simulated adviser now gets the reserve location right {share:.0%} of the "
        f"time, not 70 percent"
    )
