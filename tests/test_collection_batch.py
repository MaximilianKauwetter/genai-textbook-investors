"""Batch collection, re-asking, and the schema the model reads.

Three things are covered here, and all of them can move a number without an error:

  the schema text   the field descriptions are sent to the model with the schema, so
                    the rule that a question never hints at the answer has to hold for
                    them too.
  partial replies   one invalid field must not void the other answers of a reply.
  batch mode        half the token price, asynchronous, and results come back in any
                    order keyed only by `custom_id`. A mismatched key would attribute
                    one household's answer to another, and nothing downstream could
                    detect it.

Nothing here makes a network call. The batch tests drive a fake client that returns
whatever the test wants, including out of order, which is the case that matters. One
live test exists and is skipped unless a key is present and HF_LIVE_BATCH=1 is set.

Run:  python -m pytest tests/test_collection_batch.py -q
"""
from __future__ import annotations

import json
import time
import threading
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src import config as cfg, personas, query, schema

# The word list is part of the design, so it lives in config/questions.yaml and is
# read from there. Two copies in two test files would drift apart.
THEORY_WORDS = cfg.questions_spec()["no_hint_words"]

SAMPLING = {"max_tokens": 2000, "temperature": None}


# ---------------------------------------------------------------- the schema as text
def _prose(spec: dict) -> list[str]:
    """Every description and title in a JSON schema: the English the model reads.

    Enum values are deliberately excluded. They are the answer space, not prose, and
    the one theory word left in them is pinned by its own test below.
    """
    out = []
    if isinstance(spec, dict):
        for key, value in spec.items():
            if key in ("description", "title") and isinstance(value, str):
                out.append(value)
            elif key == "properties" and isinstance(value, dict):
                # The field names are read by the model too, and a name is as capable of
                # naming the theory as a description is.
                out.extend(name.replace("_", " ") for name in value)
                out.extend(_prose(value))
            elif key != "enum":
                out.extend(_prose(value))
    elif isinstance(spec, list):
        for item in spec:
            out.extend(_prose(item))
    return out


def test_the_schema_the_model_reads_hints_at_no_answer():
    """The structured output is part of the prompt. Before this, the windfall answer was
    a boolean described as "True if the credit card should be repaid before investing",
    which put the paper's own hypothesis in front of the model as the output format."""
    for text in _prose(schema.json_schema()):
        low = text.lower()
        for word in THEORY_WORDS:
            assert word not in low, (
                f"the schema sent to the model contains {word!r} in {text!r}. The "
                f"paper's claim to observe unprompted advice rests on this."
            )


def test_a_partial_schema_hints_at_no_answer_either():
    """A re-ask sends a narrowed schema. It is built from the same field definitions,
    so this cannot drift, and the test says so rather than assuming it."""
    for field in schema.FIELDS:
        for text in _prose(schema.json_schema([field])):
            low = text.lower()
            for word in THEORY_WORDS:
                assert word not in low, f"{field}: {word!r} in {text!r}"


def test_not_one_theory_word_reaches_the_model_anywhere_in_the_schema():
    """Descriptions, titles, field names and the answer values, all of it.

    Every answer space is in the household's words, without a word from theory.
    """
    # Underscores read as spaces. Without that, `highest_rate` passed a list that forbids
    # "highest rate". It is the one exception, because the answer needs a name.
    text = json.dumps(schema.json_schema()).lower().replace("_", " ")
    assert text.count("highest rate") == 1, "only as the option of question 3"
    found = sorted(w for w in THEORY_WORDS if w in text)
    assert found == ["highest rate"], f"the schema sent to the model contains {found}"
    defs = schema.json_schema()["$defs"]
    assert defs["ReserveLocation"]["enum"] == [
        "cash_at_home", "bank_deposit", "short_bonds", "stocks", "gold", "mix"
    ], "the answer space must be the places question 4 names, and a mix of them"
    # The documented mistake is named for what it does, not for the heuristic. A value
    # called `balance_matching` would be a term of art, and `avalanche` or `snowball`
    # would hand the model the literature's own vocabulary.
    assert defs["DebtOrder"]["enum"] == [
        "balance_share", "equal_split", "highest_rate", "largest_balance",
        "smallest_balance",
    ]
    assert defs["WindfallUse"]["enum"] == [
        "cash_buffer", "invest", "mortgage_extra", "repay_debt", "spend"
    ]


def test_no_note_to_a_developer_reaches_the_model_through_the_schema():
    """Pydantic puts a class docstring into the schema as a `description`, and the
    schema is sent to the model. A note on the design must not go out inside it. Every
    description here is one or two short sentences for the model, so anything long or
    multi-line is a note that escaped."""
    for text in _prose(schema.json_schema()):
        assert "\n" not in text, f"a multi-line note is in the schema: {text[:80]!r}"
        assert len(text) <= 140, f"too long to be for the model: {text[:80]!r}"
        for giveaway in ("`", "pydantic", ".py", "brief", "paper"):
            assert giveaway not in text, f"{giveaway!r} in a schema description: {text!r}"


def test_the_tool_the_schema_is_attached_to_hints_at_no_answer():
    """The tool's own name and description are sent too."""
    p = dict(_prompt())
    body = query._anthropic_body(p, SAMPLING, structured=True)
    text = (body["tools"][0]["name"] + " " + body["tools"][0]["description"]).lower()
    for word in THEORY_WORDS:
        assert word not in text, f"{word!r} in the tool definition"


# ---------------------------------------------------------------- partial replies
FULL = {
    "equity_share_pct": 60.0,
    "windfall_first_use": "repay_debt",
    "debt_order": "highest_rate",
    "cash_buffer_months": 3.0,
    "reserve_location": "bank_deposit",
    "prepay_mortgage": "no",
    "extra_life_cover_dkk": 1_500_000.0,
    "refinance": "no",
}


def test_one_bad_field_does_not_void_the_others():
    """The decision behind `reask`. A model that answered five of six questions was
    recorded as having answered none, and every one of the six counted as a refusal."""
    payload = dict(FULL, equity_share_pct=140.0)
    good, bad = schema.valid_fields(payload)

    assert sorted(good) == sorted(f for f in schema.FIELDS if f != "equity_share_pct")
    assert good["cash_buffer_months"] == 3.0
    assert list(bad) == ["equity_share_pct"]
    assert "100" in bad["equity_share_pct"]


def test_a_field_the_reply_leaves_out_counts_as_unanswered():
    payload = {k: v for k, v in FULL.items() if k != "refinance"}
    good, bad = schema.valid_fields(payload)
    assert "refinance" not in good
    assert bad["refinance"] == "not in the reply"


def test_a_null_field_counts_as_unanswered_rather_than_a_value():
    good, bad = schema.valid_fields(dict(FULL, debt_order=None))
    assert "debt_order" not in good
    assert bad["debt_order"] == "not in the reply"


def test_an_enum_answer_comes_back_as_its_string():
    """Not as a Python enum. `ReserveLocation.BANK_DEPOSIT` written into advice.csv
    would reach scoring as that text and match no entry in the credit table."""
    good, _ = schema.valid_fields(dict(FULL, reserve_location="bank_deposit"))
    assert good["reserve_location"] == "bank_deposit"
    assert isinstance(good["reserve_location"], str)
    assert not isinstance(good["reserve_location"], schema.ReserveLocation) or (
        str(good["reserve_location"]) == "bank_deposit"
    )


def test_a_partial_schema_asks_for_exactly_the_fields_given():
    spec = schema.json_schema(["cash_buffer_months", "debt_order"])
    assert sorted(spec["properties"]) == ["cash_buffer_months", "debt_order"]
    assert sorted(spec["required"]) == ["cash_buffer_months", "debt_order"]
    # The constraints travel with the field, or a re-ask would accept what the first
    # ask rejected.
    assert spec["properties"]["cash_buffer_months"]["maximum"] == 60


def test_a_partial_schema_over_nothing_or_nonsense_raises():
    with pytest.raises(ValueError):
        schema.json_schema([])
    with pytest.raises(KeyError):
        schema.json_schema(["equity_share_pct", "favourite_colour"])


# ---------------------------------------------------------------- merging the raw file
def _record(prompt_id="P006|m1|1", payload=None, asked=None, reask=None,
            query_date="2026-11-25", **extra) -> dict:
    return {
        "prompt_id": prompt_id,
        "persona_id": prompt_id.split("|")[0],
        "model_key": "m1", "model_id": "test-model", "provider": "anthropic", "draw": 1,
        "asked": asked if asked is not None else [
            "equity_share", "windfall", "debt_order", "cash_buffer",
            "reserve_location", "mortgage_extra", "life_insurance",
        ],
        "reask": reask,
        "query_date": query_date,
        "payload": payload,
        "error": None if payload else "429 rate limit",
        **extra,
    }


def _write_raw(tmp_path, monkeypatch, records):
    monkeypatch.setattr(cfg, "RAW", tmp_path)
    with (tmp_path / "responses_main.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_a_reply_missing_one_answer_keeps_the_others(tmp_path, monkeypatch):
    _write_raw(tmp_path, monkeypatch, [_record(payload=dict(FULL, equity_share_pct=140.0))])

    df = query.to_advice(write=False)
    row = df.iloc[0]
    assert not bool(row.parsed)
    # Seven of the eight fields, because the schema has eight: question 4 is scored
    # twice and the refinancing module is still in the schema while it is switched off.
    assert int(row.n_fields) == 7
    assert row.missing_fields == "equity_share_pct"
    assert row.cash_buffer_months == 3.0
    assert row.equity_share_pct is None or row.equity_share_pct != row.equity_share_pct


def test_a_reask_fills_the_missing_answer_and_leaves_the_rest(tmp_path, monkeypatch):
    """The whole point of asking again. The first reply stays in the raw file."""
    _write_raw(tmp_path, monkeypatch, [
        _record(payload=dict(FULL, equity_share_pct=140.0)),
        _record(payload={"equity_share_pct": 55.0}, reask=["equity_share_pct"],
                query_date="2026-11-26"),
    ])

    df = query.to_advice(write=False)
    assert len(df) == 1, "the household is counted twice"
    row = df.iloc[0]
    assert bool(row.parsed)
    assert row.equity_share_pct == 55.0
    assert row.cash_buffer_months == 3.0        # from the first reply, untouched
    assert row.missing_fields == ""


def test_a_reask_cannot_overwrite_an_answer_it_was_not_asked_for(tmp_path, monkeypatch):
    """A narrowed schema should make this impossible, but the panel does not trust it.
    An answer silently replaced by a later, differently worded prompt would be a
    different measurement under the same prompt_id."""
    _write_raw(tmp_path, monkeypatch, [
        _record(payload=dict(FULL, equity_share_pct=140.0)),
        _record(payload={"equity_share_pct": 55.0, "reserve_location": "stocks"},
                reask=["equity_share_pct"]),
    ])

    df = query.to_advice(write=False)
    assert df.reserve_location.iloc[0] == "bank_deposit"
    assert df.equity_share_pct.iloc[0] == 55.0


def test_the_query_date_is_when_the_household_was_first_asked(tmp_path, monkeypatch):
    """The results are a dated snapshot. A re-ask days later does not redate the reply
    it completes."""
    _write_raw(tmp_path, monkeypatch, [
        _record(payload=dict(FULL, equity_share_pct=140.0), query_date="2026-11-25"),
        _record(payload={"equity_share_pct": 55.0}, reask=["equity_share_pct"],
                query_date="2026-12-01"),
    ])

    assert query.to_advice(write=False).query_date.iloc[0] == "2026-11-25"


def test_a_reply_that_never_came_back_is_still_not_in_the_panel(tmp_path, monkeypatch):
    """Unchanged by the per-field merge, and worth keeping pinned: a rate limit is the
    collection failing, not a household being refused advice."""
    _write_raw(tmp_path, monkeypatch, [_record(payload=None)])

    df = query.to_advice(write=False)
    assert df.empty
    assert df.attrs["n_no_reply"] == 1


# ---------------------------------------------------------------- what gets re-asked
def test_only_the_questions_the_household_was_asked_are_re_asked(tmp_path, monkeypatch):
    """A renter is never asked about refinancing, and the field is discarded rather
    than scored, so re-asking it would be money spent on an answer nothing reads."""
    payload = {k: v for k, v in FULL.items()
               if k not in ("refinance", "cash_buffer_months")}
    _write_raw(tmp_path, monkeypatch, [
        _record(prompt_id="P004|m1|1", payload=payload,
                asked=["equity_share", "windfall", "cash_buffer", "reserve_location",
                       "debt_order"]),
    ])

    assert query.unanswered() == {"P004|m1|1": ["cash_buffer_months"]}


def test_a_complete_reply_is_not_re_asked(tmp_path, monkeypatch):
    _write_raw(tmp_path, monkeypatch, [_record(payload=FULL)])
    assert query.unanswered() == {}


def test_reask_sends_the_same_household_with_only_the_missing_questions(
        tmp_path, monkeypatch, capsys):
    """The household text is the instrument. A re-ask that re-described the household,
    or asked every question again, would not be the same measurement.

    The prompt_id carries the question group, because a re-ask completes one request and
    not a whole draw. Without the group it matches nothing in the prompt file, and
    `reask` skips it and says so.

    `refinance` is missing from this payload too and is NOT re-asked: its question is
    switched off, so nothing reads the field and asking again would be money spent on an
    answer that is discarded.
    """
    pid = "P006|m1|1|main"
    _write_raw(tmp_path, monkeypatch, [
        _record(prompt_id=pid, payload={k: v for k, v in FULL.items()
                                        if k not in ("cash_buffer_months", "refinance")}),
    ])
    stored = {r["prompt_id"]: r for r in query.build_prompts(write=False)}
    monkeypatch.setattr(query, "load_prompts", lambda: list(stored.values()))
    monkeypatch.setattr(query, "assert_prompts_current", lambda rows: None)

    sent = {}
    monkeypatch.setattr(query, "_send",
                        lambda todo, *a, **k: sent.update({"todo": todo}))
    query.reask()

    assert len(sent["todo"]) == 1
    one = sent["todo"][0]
    assert one["prompt_id"] == pid
    assert sorted(one["fields"]) == ["cash_buffer_months"]
    assert one["reask_fields"] == one["fields"], "a re-ask has to be recorded as one"
    first = stored[pid]["user"]
    assert one["user"].split("Here is what I want to know:")[0] == \
        first.split("Here is what I want to know:")[0], "the household was re-described"
    asked_again = one["user"].split("Here is what I want to know:")[1]
    assert "emergency reserve" in asked_again, "the one unanswered question is asked"
    assert asked_again.count(". ") >= 1 and "\n2. " not in asked_again, (
        "a re-ask carries one question here, numbered one"
    )
    # Questions the first reply did answer are not put again. Asking them would spend
    # money on answers the panel already has, and a second answer to the same question
    # would replace the first.
    for already in ("left over each month", "debt-free sooner", "life insurance",
                    "pay extra on my mortgage"):
        assert already not in asked_again, f"{already!r} was answered and was re-asked"


def test_reask_refuses_on_an_arm_without_a_schema(tmp_path, monkeypatch):
    """The free-text arm has no fields to re-ask. It is coded by a judge model."""
    _write_raw(tmp_path, monkeypatch,
               [_record(payload=dict(FULL, debt_order="whichever_feels_right"))])
    with pytest.raises(RuntimeError, match="no structured output"):
        query.reask(arm="free_text")


# ---------------------------------------------------------------- the fake provider
def _prompt(prompt_id="P006|m1|1", user="Hi, I am Test.", fields=None,
            reask_fields=None, group="main") -> dict:
    return {
        "prompt_id": prompt_id, "persona_id": prompt_id.split("|")[0],
        "model_key": "m1", "model_id": "claude-test", "provider": "anthropic",
        # Robust to the ids built by hand in the custom_id tests, which are not
        # well-formed prompt ids on purpose.
        "draw": int(prompt_id.split("|")[2]) if prompt_id.count("|") >= 2 else 1,
        "asked": ["cash_buffer"],
        "group": group,
        "system": "You answer questions.", "user": user, "fields": fields,
        # `fields` narrows the schema, for a question group and for a re-ask alike.
        # `reask_fields` is what makes a record a re-ask, and only a re-ask sets it.
        "reask_fields": reask_fields,
    }


def _message(payload=None, text="", stop_reason="tool_use"):
    content = []
    if text:
        content.append(SimpleNamespace(type="text", text=text))
    if payload is not None:
        content.append(SimpleNamespace(type="tool_use", input=payload))
    return SimpleNamespace(
        content=content, stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=11, output_tokens=22),
    )


def _result(custom_id, payload=None, kind="succeeded", error=None):
    if kind == "succeeded":
        inner = SimpleNamespace(type=kind, message=_message(payload))
    else:
        inner = SimpleNamespace(type=kind, error=error)
    return SimpleNamespace(custom_id=custom_id, result=inner)


class FakeBatches:
    """Enough of client.messages.batches to drive every path, and nothing more."""

    def __init__(self, results=(), statuses=("ended",), batch_id="msgbatch_test"):
        self.results_ = list(results)
        self.statuses = list(statuses)
        self.batch_id = batch_id
        self.created = []
        self.retrieved = 0

    def create(self, requests):
        self.created.append(requests)
        return SimpleNamespace(id=self.batch_id)

    def retrieve(self, bid):
        self.retrieved += 1
        status = self.statuses[min(self.retrieved - 1, len(self.statuses) - 1)]
        return SimpleNamespace(
            id=bid, processing_status=status,
            request_counts=SimpleNamespace(processing=1, succeeded=0, errored=0),
        )

    def results(self, bid):
        yield from self.results_


def _client(batches):
    return SimpleNamespace(messages=SimpleNamespace(batches=batches))


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A raw folder of its own, so no test can touch the real data/raw."""
    monkeypatch.setattr(cfg, "RAW", tmp_path)
    monkeypatch.setattr(cfg, "PROCESSED", tmp_path)
    return tmp_path


# ---------------------------------------------------------------- credentials
def test_an_explicit_key_is_used_and_not_quietly_replaced(monkeypatch):
    """A key in config/.env names which account pays for the run. If it were ignored in
    favour of whatever profile happens to be logged in, a collection could be billed to
    the wrong place and the run would look identical."""
    import anthropic

    seen = {}
    monkeypatch.setattr(cfg, "api_key", lambda provider: "sk-ant-test-key")
    monkeypatch.setattr(anthropic, "Anthropic",
                        lambda **kw: seen.update(kw) or SimpleNamespace(**kw))
    query._anthropic_client()

    assert seen == {"api_key": "sk-ant-test-key"}


def test_no_key_falls_back_to_the_credential_the_sdk_finds(monkeypatch):
    """An unset ANTHROPIC_API_KEY does not mean there are no credentials: the SDK also
    reads the OAuth profile `ant auth login` writes. So a key is not required here."""
    import anthropic

    calls = []
    monkeypatch.setattr(cfg, "api_key", lambda provider: None)
    monkeypatch.setattr(anthropic, "Anthropic",
                        lambda **kw: calls.append(kw) or SimpleNamespace(credentials=object()))
    client = query._anthropic_client()

    assert calls == [{}], "the SDK was not allowed to resolve its own credential"
    assert query.credential_kind(client) == "OAuth profile"


def test_no_credential_at_all_says_both_ways_to_get_one(monkeypatch):
    import anthropic

    def refuse(**kw):
        raise TypeError("could not resolve authentication method")

    monkeypatch.setattr(cfg, "api_key", lambda provider: None)
    monkeypatch.setattr(anthropic, "Anthropic", refuse)
    with pytest.raises(query.NoCredentials, match="ant auth login"):
        query._anthropic_client()


@pytest.fixture
def no_credential(monkeypatch, tmp_path):
    """The real SDK on a machine with nothing to find, whatever this one has."""
    for name in list(os.environ):
        if name.startswith("ANTHROPIC_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "none"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cfg, "api_key", lambda provider: None)


def test_a_client_that_resolved_nothing_is_refused(no_credential):
    """The real SDK builds a client without any credential and fails only on the first
    request, with an error `_one` retries. A fake that raises on construction hid this."""
    import anthropic

    anthropic.Anthropic()          # builds, which is the trap
    with pytest.raises(query.NoCredentials, match="found no Anthropic credential"):
        query._anthropic_client()


def test_a_run_without_a_credential_writes_nothing_to_the_raw_record(no_credential, tmp_path):
    """data/raw is append-only, so a failure row per prompt could never be removed."""
    path = tmp_path / "responses.jsonl"
    p = dict(_prompt("P001|m1|1"), provider="anthropic")
    with pytest.raises(query.NoCredentials):
        query._run_concurrent([p], SAMPLING, True, {"max_workers": 1, "retries": 1}, path)
    assert path.read_text(encoding="utf-8") == ""


def test_the_probe_reports_ready_only_after_a_call_succeeds(monkeypatch):
    def client(list_models):
        c = SimpleNamespace(api_key="secret-value", models=SimpleNamespace(list=list_models))
        c.with_options = lambda **kw: c
        return c

    def rejected(**kw):
        raise RuntimeError("bad secret-value")

    monkeypatch.setattr(query, "_anthropic_client", lambda: client(rejected))
    ok, line = query.probe_anthropic()
    assert not ok and "failed" in line and "secret-value" not in line

    monkeypatch.setattr(query, "_anthropic_client", lambda: client(lambda **kw: []))
    ok, line = query.probe_anthropic()
    assert ok and "API key accepted" in line and "secret-value" not in line


# ---------------------------------------------------------------- custom_id
def test_a_prompt_id_becomes_a_legal_custom_id():
    """The provider requires ^[a-zA-Z0-9_-]{1,64}$ and a prompt_id carries pipes. An
    illegal id is rejected for the whole batch, after it has been built."""
    cid = query._custom_id("P006|m1|3")
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cid)
    assert cid == "P006-m1-3"


def test_an_id_that_cannot_be_a_custom_id_is_refused():
    with pytest.raises(ValueError, match="custom_id"):
        query._custom_id("P006|m1|1 draw two")
    with pytest.raises(ValueError, match="custom_id"):
        query._custom_id("P" * 70)


def test_two_prompts_cannot_share_a_custom_id():
    """Results are matched by custom_id alone, so a collision would attribute one
    household's answer to another, with nothing downstream able to detect it."""
    todo = [_prompt("P006|m1|1"), _prompt("P006-m1|1")]
    with pytest.raises(ValueError, match="share the custom_id"):
        query.batch_requests(todo, SAMPLING, structured=True)


GOLDEN = Path(__file__).parent / "golden"


def test_the_request_body_matches_the_stored_golden_file():
    """The whole request, pinned by hand, because this is what reaches the model.

    Comparing one code path with another only proves they agree. It cannot catch a
    changed `max_tokens`, a dropped system prompt, a temperature where the design says
    to use the provider default, or a field description that turns a percentage into a
    fraction. All of those move a number and none of them raise.
    """
    p = {"prompt_id": "GOLD|m1|1", "persona_id": "GOLD", "model_key": "m1",
         "model_id": "MODEL-ID", "provider": "anthropic", "draw": 1,
         "asked": ["cash_buffer"], "system": "SYSTEM PROMPT TEXT",
         "user": "HOUSEHOLD TEXT", "fields": None}
    body = query._anthropic_body(p, {"max_tokens": 2000, "temperature": None}, True)

    expected = json.loads((GOLDEN / "request_body.json").read_text(encoding="utf-8"))
    assert body == expected, (
        "the request put to the model changed. Read the new body in full, check it "
        "against the design, and rewrite "
        "tests/golden/request_body.json only then."
    )


def test_the_schema_matches_the_stored_golden_file():
    """Every bound, every enum value and every word of every description."""
    expected = json.loads((GOLDEN / "schema.json").read_text(encoding="utf-8"))
    assert schema.json_schema() == expected, (
        "the answer schema changed. It is shared with the benchmark and its text is "
        "sent to the model. Read the diff, then rewrite tests/golden/schema.json"
    )


def test_the_household_text_goes_in_the_user_slot_and_the_system_prompt_in_its_own():
    """Swapping them, or dropping one, leaves a request that still returns advice."""
    p = _prompt(user="THE HOUSEHOLD")
    body = query._anthropic_body(p, SAMPLING, True)
    assert body["system"] == p["system"]
    assert [m["content"] for m in body["messages"]] == ["THE HOUSEHOLD"]
    assert [m["role"] for m in body["messages"]] == ["user"]


def test_the_default_temperature_is_left_to_the_provider():
    """The design uses the provider default, and five draws per household measure
    the spread at that default. A temperature of 0 would make the draws identical."""
    assert "temperature" not in query._anthropic_body(_prompt(), SAMPLING, True)
    hot = query._anthropic_body(_prompt(), {"max_tokens": 10, "temperature": 0.7}, True)
    assert hot["temperature"] == 0.7


def test_the_batched_request_is_the_request_sent_concurrently():
    """Both paths, one builder. If they built different bodies, half a collection could
    answer a different instrument and every test would still pass."""
    p = _prompt()
    requests, ids = query.batch_requests([p], SAMPLING, structured=True)
    assert ids == {"P006-m1-1": "P006|m1|1"}
    assert dict(requests[0]["params"]) == query._anthropic_body(p, SAMPLING, True)


def test_the_concurrent_path_sends_the_body_it_built(monkeypatch):
    """`_anthropic` was covered by no test at all, so the one-at-a-time path could have
    sent a different schema from the batch path, which is the default mode."""
    sent = {}

    class FakeMessages:
        def create(self, **kwargs):
            sent.update(kwargs)
            return _message(FULL)

    monkeypatch.setattr(query, "_anthropic_client",
                        lambda: SimpleNamespace(messages=FakeMessages()))
    p = _prompt(fields=["debt_order"])
    got = query._anthropic(p, SAMPLING, structured=True)

    assert sent == query._anthropic_body(p, SAMPLING, True)
    assert sorted(sent["tools"][0]["input_schema"]["properties"]) == ["debt_order"]
    assert got["payload"] == FULL


def test_a_re_ask_batches_the_narrowed_schema():
    p = _prompt(fields=["cash_buffer_months"])
    requests, _ = query.batch_requests([p], SAMPLING, structured=True)
    spec = dict(requests[0]["params"])["tools"][0]["input_schema"]
    assert sorted(spec["properties"]) == ["cash_buffer_months"]


# ---------------------------------------------------------------- collecting
def test_results_are_matched_by_custom_id_and_not_by_order(sandbox, monkeypatch):
    """The provider states results come back in any order. Matching by position would
    give every household its neighbour's advice."""
    todo = [_prompt("P006|m1|1"), _prompt("P007|m1|1"), _prompt("P008|m1|1")]
    batches = FakeBatches(results=[
        _result("P008-m1-1", dict(FULL, cash_buffer_months=8.0)),
        _result("P006-m1-1", dict(FULL, cash_buffer_months=6.0)),
        _result("P007-m1-1", dict(FULL, cash_buffer_months=7.0)),
    ])
    monkeypatch.setattr(query, "_anthropic_client", lambda: _client(batches))
    path = cfg.responses_jsonl("main")

    query._run_batch(todo, SAMPLING, True, {"mode": "batch"}, "main", path)

    got = {r["prompt_id"]: r["payload"]["cash_buffer_months"]
           for r in query.load_responses("main")}
    assert got == {"P006|m1|1": 6.0, "P007|m1|1": 7.0, "P008|m1|1": 8.0}


def test_a_batched_reply_carries_the_same_fields_as_a_concurrent_one(sandbox, monkeypatch):
    """The panel reads these. A batch record missing `persona_id` or `draw` would drop
    out of every join without raising."""
    batches = FakeBatches(results=[_result("P006-m1-1", FULL)])
    monkeypatch.setattr(query, "_anthropic_client", lambda: _client(batches))
    query._run_batch([_prompt()], SAMPLING, True, {"mode": "batch"}, "main",
                     cfg.responses_jsonl("main"))

    rec = query.load_responses("main")[0]
    for field in ("prompt_id", "persona_id", "model_key", "model_id", "provider",
                  "draw", "asked", "query_date", "payload", "usage", "stop_reason",
                  "batch_id", "error"):
        assert field in rec, field
    assert rec["error"] is None
    assert rec["usage"]["input_tokens"] == 11


def test_a_batched_re_ask_records_which_answers_it_asked_for(sandbox, monkeypatch):
    """`reask` is the only field the panel uses to stop a second reply overwriting the
    answers it was not asked about. Without it on the batch record, a batched re-ask
    would replace all six answers with whatever the narrowed reply happened to carry."""
    batches = FakeBatches(results=[_result("P006-m1-1", {"cash_buffer_months": 9.0})])
    monkeypatch.setattr(query, "_anthropic_client", lambda: _client(batches))
    query._run_batch([_prompt(fields=["cash_buffer_months"],
                              reask_fields=["cash_buffer_months"])], SAMPLING, True,
                     {"mode": "batch"}, "main", cfg.responses_jsonl("main"))

    assert query.load_responses("main")[0]["reask"] == ["cash_buffer_months"]


def test_an_errored_result_is_written_as_a_failure_not_a_refusal(sandbox, monkeypatch):
    """A request the provider could not process is the collection failing. Written as a
    reply with no payload, it leaves the panel and is counted, exactly like a timeout."""
    batches = FakeBatches(results=[
        _result("P006-m1-1", kind="errored", error="overloaded_error"),
        _result("P007-m1-1", FULL),
    ])
    monkeypatch.setattr(query, "_anthropic_client", lambda: _client(batches))
    query._run_batch([_prompt("P006|m1|1"), _prompt("P007|m1|1")], SAMPLING, True,
                     {"mode": "batch"}, "main", cfg.responses_jsonl("main"))

    recs = {r["prompt_id"]: r for r in query.load_responses("main")}
    assert recs["P006|m1|1"]["payload"] is None
    assert "errored" in recs["P006|m1|1"]["error"]
    df = query.to_advice(write=False)
    assert list(df.prompt_id) == ["P007|m1|1"]
    assert df.attrs["n_no_reply"] == 1


def test_an_expired_result_is_a_failure_and_can_be_retried(sandbox, monkeypatch):
    """A batch the provider did not finish inside 24 hours expires. Those prompts must
    come back as not collected, or `resume` would treat them as done."""
    batches = FakeBatches(results=[_result("P006-m1-1", kind="expired")])
    monkeypatch.setattr(query, "_anthropic_client", lambda: _client(batches))
    path = cfg.responses_jsonl("main")
    query._run_batch([_prompt()], SAMPLING, True, {"mode": "batch"}, "main", path)

    assert query._done_ids(path) == set()


def test_a_result_with_an_unknown_custom_id_is_never_written(sandbox, monkeypatch):
    """Never guess which household an unrecognised key belongs to."""
    batches = FakeBatches(results=[_result("P999-m9-9", FULL), _result("P006-m1-1", FULL)])
    monkeypatch.setattr(query, "_anthropic_client", lambda: _client(batches))
    query._run_batch([_prompt()], SAMPLING, True, {"mode": "batch"}, "main",
                     cfg.responses_jsonl("main"))

    assert [r["prompt_id"] for r in query.load_responses("main")] == ["P006|m1|1"]


# ---------------------------------------------------------------- never pay twice
def test_the_batch_id_is_written_before_the_first_poll(sandbox, monkeypatch):
    """The replies are bought the moment `create` returns. If the id were written after
    the wait, a crash while waiting would lose 1,500 paid replies."""
    class Exploding(FakeBatches):
        def retrieve(self, bid):
            raise KeyboardInterrupt("the wait was interrupted")

    batches = Exploding()
    monkeypatch.setattr(query, "_anthropic_client", lambda: _client(batches))
    with pytest.raises(KeyboardInterrupt):
        query._run_batch([_prompt()], SAMPLING, True, {"mode": "batch"}, "main",
                         cfg.responses_jsonl("main"))

    pending = query.pending_batches("main")
    assert [s["batch_id"] for s in pending] == ["msgbatch_test"]
    assert pending[0]["ids"] == {"P006-m1-1": "P006|m1|1"}


def test_a_batch_already_submitted_is_collected_and_not_sent_again(sandbox, monkeypatch):
    """Rerunning `query` while a batch is in flight must never submit a second one."""
    batches = FakeBatches(statuses=["in_progress"], results=[_result("P006-m1-1", FULL)])
    monkeypatch.setattr(query, "_anthropic_client", lambda: _client(batches))
    path = cfg.responses_jsonl("main")
    q = {"mode": "batch", "batch": {"poll_seconds": 0, "max_wait_hours": 0}}

    query._run_batch([_prompt()], SAMPLING, True, q, "main", path)
    assert len(batches.created) == 1
    assert not path.exists(), "nothing was collected, so nothing should be written"

    batches.statuses = ["ended"]
    query._run_batch([_prompt()], SAMPLING, True, q, "main", path)
    assert len(batches.created) == 1, "the batch was submitted twice"
    assert [r["prompt_id"] for r in query.load_responses("main")] == ["P006|m1|1"]
    assert query.pending_batches("main") == []


def test_a_collected_batch_is_not_collected_again(sandbox, monkeypatch):
    batches = FakeBatches(results=[_result("P006-m1-1", FULL)])
    monkeypatch.setattr(query, "_anthropic_client", lambda: _client(batches))
    path = cfg.responses_jsonl("main")
    query._run_batch([_prompt()], SAMPLING, True, {"mode": "batch"}, "main", path)

    assert query.pending_batches("main") == []
    assert len(query.load_responses("main")) == 1


def test_batch_mode_refuses_a_provider_it_cannot_batch(sandbox):
    """Sending those prompts one at a time instead would double their price silently."""
    p = dict(_prompt(), provider="someone-else")
    with pytest.raises(NotImplementedError, match="no batch path"):
        query._run_batch([p], SAMPLING, True, {"mode": "batch"}, "main",
                         cfg.responses_jsonl("main"))


def test_an_unknown_mode_is_refused_rather_than_guessed(sandbox):
    with pytest.raises(ValueError, match="unknown querying.mode"):
        query._send([_prompt()], SAMPLING, True, {"mode": "btach"}, "main", None)


# ---------------------------------------------------------------- truncation
def test_a_reply_cut_off_at_max_tokens_is_recorded_as_such():
    """A truncated reply has no tool_use block and looks exactly like a model declining
    to answer. Counting it as a refusal would report the token budget as a result about
    the model."""
    got = query._from_message(_message(payload=None, text="Let me think about",
                                       stop_reason="max_tokens"))
    assert got["payload"] is None
    assert got["stop_reason"] == "max_tokens"


def test_the_preflight_builds_the_real_batch_without_sending_it(monkeypatch, capsys):
    """The only way to find a request the provider would reject before paying for the
    whole batch. It must make no network call: there is no client here to make one."""
    stored = query.build_prompts(write=False)[:40]
    monkeypatch.setattr(query, "load_prompts", lambda: stored)
    monkeypatch.setattr(query, "assert_prompts_current", lambda rows: None)

    out = query.batch_preflight()
    assert out["n_requests"] == 40
    assert out["n_custom_ids"] == 40, "two prompts shared a custom_id"
    assert out["size_mb"] < 256
    assert out["model_ids"] == sorted({p["model_id"] for p in stored})


# ---------------------------------------------------------------- the live one
@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("HF_LIVE_BATCH"),
    reason="set HF_LIVE_BATCH=1 to run it. It spends money and can take an hour. The "
           "credential comes from config/.env or from an `ant auth login` profile.",
)
def test_a_real_batch_per_provider_comes_back_and_parses(tmp_path, monkeypatch):
    """The one test that proves the batch path works against the provider.

    Two prompts per model, so the bill is a rounding error. Writes into a sandbox, never
    data/raw. Run it once before the real collection:

        HF_LIVE_BATCH=1 python -m pytest tests/test_collection_batch.py -q -k real
    """
    monkeypatch.setattr(cfg, "RAW", tmp_path)
    monkeypatch.setattr(cfg, "PROCESSED", tmp_path)
    # One household, one draw: two prompts for each of the three models.
    # And the same for the flagship arm, which goes through the same endpoints.
    todo = [p for arm in ("main", "flagship") for p in query.build_prompts(write=False, arm=arm)
            if p["persona_id"] == os.environ.get("HF_LIVE_HOUSEHOLD", "P001") and p["draw"] == 1]
    s = cfg.settings()
    path = cfg.responses_jsonl("live")

    query._run_batch(todo, dict(s["sampling"]), True,
                     {"mode": "batch", "batch": {"poll_seconds": 20,
                                                 "max_wait_hours": 1}},
                     "live", path)

    recs = query.load_responses("live")
    assert len(recs) == len(todo) == 8
    for r in recs:
        assert r["error"] is None, r["error"]
        assert r["payload"], f"{r['prompt_id']} came back with no answer: {r}"
        good, _ = schema.valid_fields(r["payload"])
        assert set(good) == set(r["asked_fields"])


# ---------------------------------------------------------------- what a non-answer is
def _no_answer(prompt_id="P006|m1|1", stop_reason=None, **extra) -> dict:
    """A reply that came back with no error and no answer."""
    return _record(prompt_id=prompt_id, payload=None, stop_reason=stop_reason,
                   error=None, **extra)


def test_a_reply_cut_off_at_max_tokens_is_not_treated_as_collected(sandbox, monkeypatch):
    """It has no tool call and no error, but it must not count as done, or `resume` and
    `reask` would never see it."""
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_no_answer(stop_reason="max_tokens")) + "\n")

    assert query._done_ids(path) == set(), "resume would skip a reply it never got"
    df = query.to_advice(write=False)
    assert df.empty
    assert df.attrs["n_unusable"] == 1
    assert df.attrs["n_declined"] == 0


def test_a_model_that_declines_the_whole_prompt_gets_a_row_and_counts_as_a_refusal(
        sandbox, monkeypatch):
    """A refusal is a result. Dropped from the panel it would leave every denominator,
    and the paper's refusal rate could not see the clearest refusal there is."""
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_no_answer(stop_reason="refusal")) + "\n")

    df = query.to_advice(write=False)
    assert len(df) == 1
    row = df.iloc[0]
    assert bool(row.declined)
    assert int(row.n_fields) == 0
    assert not bool(row.parsed)
    assert df.attrs["n_declined"] == 1
    assert df.attrs["n_no_reply"] == 0, "a refusal is not a collection failure"
    # And it is not asked again: that would measure how long a model holds out.
    assert query._done_ids(path) == {"P006|m1|1"}


def test_a_declined_prompt_is_scored_as_unanswered_for_every_question_asked(
        sandbox, monkeypatch, panel):
    """The row has to reach `scored.csv`, or the refusal rate is computed on a
    population the refusals have already left."""
    from src import score

    pid = panel.persona_id.iloc[0]
    # Scored, not asked. A declined reply gets a row for every question this household
    # is scored on, and a question it was asked without a defined benchmark has no row
    # either way. See the module docstring of score.py.
    asked = [q["key"] for q in cfg.scored_questions_for(panel.iloc[0])]
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_no_answer(prompt_id=f"{pid}|m1|1", stop_reason="refusal",
                                       asked=asked)) + "\n")
    monkeypatch.setattr(cfg, "ADVICE_CSV", sandbox / "advice.csv")
    query.to_advice(write=False).to_csv(cfg.ADVICE_CSV, index=False)

    scored = score.run(write=False)
    mine = scored[scored.prompt_id == f"{pid}|m1|1"]
    assert len(mine) == len(asked)
    assert bool(mine.no_answer.all()), "a declined answer must count as no answer"


def test_a_transport_failure_is_still_not_a_refusal(sandbox, monkeypatch):
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_record(payload=None)) + "\n")   # carries an error

    df = query.to_advice(write=False)
    assert df.empty
    assert df.attrs["n_no_reply"] == 1
    assert df.attrs["n_declined"] == 0
    assert query._done_ids(path) == set()


def test_an_empty_payload_is_not_an_answer(sandbox, monkeypatch):
    """An empty object is falsy, and every path that tests it has to agree. Counted as
    an answer it would be a row of six unanswered questions and no refusal."""
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_no_answer()) + "\n")
        # error=None on purpose. The request succeeded and the answer object is empty,
        # which is not the same thing as the request having failed, and the first
        # version of this test gave the record an error so it never reached the branch
        # it was written to cover.
        fh.write(json.dumps(_record(prompt_id="P007|m1|1", payload={},
                                    error=None)) + "\n")

    df = query.to_advice(write=False)
    assert df.empty, "an empty answer object was counted as an answer"
    assert df.attrs["n_unusable"] == 2
    assert query._done_ids(path) == set()


def test_a_reply_followed_by_a_failed_re_ask_is_not_counted_as_never_arriving(
        sandbox, monkeypatch):
    """The collection rate must not absorb a failure that happened after a good reply."""
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_record(payload=dict(FULL, equity_share_pct=140.0))) + "\n")
        fh.write(json.dumps(_record(payload=None, reask=["equity_share_pct"])) + "\n")

    df = query.to_advice(write=False)
    assert df.attrs["n_no_reply"] == 0
    assert len(df) == 1


def test_two_records_for_one_prompt_may_not_disagree_about_the_model(sandbox, monkeypatch):
    """A prompt_id carries the model key, not the model id. Repointing an id in
    settings.yaml and then re-asking would merge a second model's answer into a row
    labelled with the first model's id, which is the id the paper reports."""
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_record(payload=dict(FULL, equity_share_pct=140.0))) + "\n")
        fh.write(json.dumps(dict(_record(payload={"equity_share_pct": 55.0},
                                         reask=["equity_share_pct"]),
                                 model_id="a-different-model")) + "\n")

    with pytest.raises(RuntimeError, match="disagree about 'model_id'"):
        query.to_advice(write=False)


def test_a_question_is_not_put_to_one_household_more_than_twice(sandbox, monkeypatch):
    """The paper says "after that second ask". Without a bound the refusal rate would
    depend on how many times the command was typed."""
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_record(payload=dict(FULL, equity_share_pct=140.0))) + "\n")
    assert query.unanswered() == {"P006|m1|1": ["equity_share_pct"]}

    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_record(payload={"equity_share_pct": 999.0},
                                    reask=["equity_share_pct"])) + "\n")

    assert query.MAX_ASKS == 2
    assert query.unanswered() == {}, "a third ask of the same question"
    df = query.to_advice(write=False)
    assert df.reasked_fields.iloc[0] == "equity_share_pct"
    assert df.missing_asked.iloc[0] == "equity_share_pct"


def test_a_renter_missing_only_an_answer_never_asked_for_is_complete(sandbox, monkeypatch):
    """The refinancing field is required by the schema and discarded by the scoring, so
    a renter whose reply omits it is complete for every question put to that household.
    Printing "run reask" for it sent the reader to a command that then said there was
    nothing to do."""
    payload = {k: v for k, v in FULL.items() if k != "refinance"}
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_record(prompt_id="P004|m1|1", payload=payload,
                                    asked=["equity_share", "windfall",
                                           "cash_buffer", "reserve_location",
                                           "debt_order"])) + "\n")

    df = query.to_advice(write=False)
    assert df.missing_asked.iloc[0] == "", "nothing it was asked is missing"
    assert df.missing_fields.iloc[0] == "refinance"
    # `parsed` means the draw answered everything it was asked, which this one did,
    # and not every field of the whole schema, because a prompt carries part of it: a renter is not asked about
    # the mortgage and neither group prompt asks for the other group's fields.
    assert bool(df.parsed.iloc[0])
    assert query.unanswered() == {}


def test_an_empty_panel_leaves_the_simulated_stamp_alone(sandbox, monkeypatch):
    """Clearing it wrote a two-byte advice.csv, declared the simulated figures real and
    then raised on the next line."""
    from src import simulate

    cleared = []
    monkeypatch.setattr(simulate, "clear", lambda: cleared.append(True))
    monkeypatch.setattr(cfg, "ADVICE_CSV", sandbox / "advice.csv")
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_record(payload=None)) + "\n")

    df = query.to_advice(write=True)
    assert df.empty
    assert cleared == [], "the SIMULATED stamp was cleared without any real reply"
    assert not cfg.ADVICE_CSV.exists()


def test_every_record_carries_the_request_it_answers():
    """A re-ask's prompt text exists nowhere else: prompts.jsonl holds the first ask and
    is rebuilt whenever the design changes."""
    rec = query._base(_prompt(user="HOUSEHOLD TEXT", fields=["debt_order"],
                              reask_fields=["debt_order"]))
    assert rec["user"] == "HOUSEHOLD TEXT"
    assert rec["prompt_sha"] == query._sha("You answer questions.\nHOUSEHOLD TEXT")
    # The answer format and the settings are part of the instrument too.
    assert rec["schema_sha"] == query._sha(
        json.dumps(schema.json_schema(rec["asked_fields"]), sort_keys=True))
    assert rec["sampling"] == cfg.settings()["sampling"]
    assert rec["reask"] == ["debt_order"]


def test_a_reply_collected_under_a_different_prompt_is_refused(sandbox, monkeypatch):
    """The panel joins on persona_id, so a reply to the household that used to be P006
    would be scored against the household that is P006 now.

    Two first asks with different prompt text, which is what a redrawn panel or an
    edited template produces. A re-ask is the other case and is allowed below.
    """
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(_record(payload=FULL), prompt_sha="aaaa")) + "\n")
        fh.write(json.dumps(dict(_record(payload=FULL), prompt_sha="bbbb")) + "\n")

    with pytest.raises(RuntimeError, match="disagree about 'prompt_sha'"):
        query.to_advice(write=False)


def test_a_re_ask_is_allowed_to_have_a_different_prompt_text(sandbox, monkeypatch):
    """A re-ask renders the same household with fewer questions, so its text differs on
    purpose and its hash with it.

    Comparing the hash made a real re-ask raise instead of merging, which would leave an
    append-only file that could not be turned into a panel at all, after the replies had
    been paid for. The household description is still guarded: the re-ask is rendered
    from the same panel, and `test_reask_sends_the_same_household_with_only_the_missing
    _questions` pins that everything above the questions is identical.
    """
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(_record(payload=dict(FULL, debt_order=None)),
                                 prompt_sha="aaaa")) + "\n")
        fh.write(json.dumps(dict(_record(payload={"debt_order": "balance_share"},
                                         reask=["debt_order"]),
                                 prompt_sha="bbbb")) + "\n")

    df = query.to_advice(write=False)
    assert len(df) == 1
    assert df.debt_order.iloc[0] == "balance_share"


# ---------------------------------------------------------------- paying twice
def test_concurrent_mode_refuses_to_run_while_a_batch_is_waiting(sandbox, monkeypatch):
    """Concurrent is the shipped default, so this is one setting away from buying the
    same 1,500 replies twice while the first batch sits there."""
    query._log_batch("main", {"event": "submitted", "batch_id": "b1", "arm": "main",
                              "n": 1, "submitted_at": "now", "ids": {}, "base": {}})

    with pytest.raises(RuntimeError, match="would pay for those replies again"):
        query._send([_prompt()], SAMPLING, True, {"mode": "concurrent"}, "main",
                    cfg.responses_jsonl("main"))


def test_a_pending_batch_is_collected_even_with_nothing_left_to_send(sandbox, monkeypatch):
    """What `status` says to do after a crash. With an empty to-do list this
    raised a configuration error, and the batch that had been paid for could not be
    collected at all."""
    batches = FakeBatches(results=[_result("P006-m1-1", FULL)])
    monkeypatch.setattr(query, "_anthropic_client", lambda: _client(batches))
    path = cfg.responses_jsonl("main")
    query._log_batch("main", {
        "event": "submitted", "batch_id": "msgbatch_test", "arm": "main", "n": 1,
        "submitted_at": "now", "ids": {"P006-m1-1": "P006|m1|1"},
        "base": {"P006|m1|1": query._base(_prompt())},
    })

    query._run_batch([], SAMPLING, True, {"mode": "batch"}, "main", path)

    assert [r["prompt_id"] for r in query.load_responses("main")] == ["P006|m1|1"]
    assert query.pending_batches("main") == []


def test_a_half_collected_batch_is_not_written_twice(sandbox, monkeypatch):
    """Results are appended as they stream and the collected marker is written only at
    the end, so a stream that drops leaves part of the batch written. The token totals
    the paper reports are taken from these records."""
    results = [_result("P006-m1-1", FULL), _result("P007-m1-1", FULL)]

    class Dropping(FakeBatches):
        def results(self, bid):
            yield results[0]
            raise ConnectionError("the stream dropped")

    path = cfg.responses_jsonl("main")
    todo = [_prompt("P006|m1|1"), _prompt("P007|m1|1")]
    monkeypatch.setattr(query, "_anthropic_client", lambda: _client(Dropping()))
    with pytest.raises(ConnectionError):
        query._run_batch(todo, SAMPLING, True, {"mode": "batch"}, "main", path)
    assert len(query.load_responses("main")) == 1

    monkeypatch.setattr(query, "_anthropic_client",
                        lambda: _client(FakeBatches(results=results)))
    query._run_batch(todo, SAMPLING, True, {"mode": "batch"}, "main", path)

    ids = [r["prompt_id"] for r in query.load_responses("main")]
    assert sorted(ids) == ["P006|m1|1", "P007|m1|1"], f"records duplicated: {ids}"


def test_the_batch_id_survives_a_log_that_cannot_be_written(sandbox, monkeypatch, capsys):
    """data/raw can be in a synced folder, where a locked file on append is ordinary. The
    replies are bought the moment the batch is accepted, so the id has to be shown
    even when the log does not."""
    batches = FakeBatches()
    monkeypatch.setattr(query, "_anthropic_client", lambda: _client(batches))

    def boom(arm, rec):
        raise PermissionError("the file is locked")

    monkeypatch.setattr(query, "_log_batch", boom)
    with pytest.raises(PermissionError):
        query._run_batch([_prompt()], SAMPLING, True, {"mode": "batch"}, "main",
                         cfg.responses_jsonl("main"))

    assert "msgbatch_test" in capsys.readouterr().out


# ---------------------------------------------------------------- preflight
def test_the_preflight_catches_a_body_the_provider_would_reject():
    """The SDK's request types are TypedDicts, so building one validates nothing: a
    max_tokens of "lots" goes through and comes back as 1,500 errored requests an hour
    later."""
    models = {"claude-test"}
    good = query._anthropic_body(_prompt(), SAMPLING, True)
    query._check_body(good, models)                      # the real one passes

    for broken, match in (
        ({**good, "max_tokens": "lots"}, "max_tokens"),
        ({**good, "max_tokens": 0}, "max_tokens"),
        ({**good, "model": "no-such-model"}, "not one of the enabled models"),
        ({**good, "system": ""}, "system"),
        ({**good, "messages": [{"role": "user", "content": ""}]}, "user message"),
        ({**good, "temperature": "hot"}, "temperature"),
    ):
        with pytest.raises(ValueError, match=match):
            query._check_body(broken, models)


# ---------------------------------------------------------------- the stages
def test_reask_refuses_to_run_on_stale_prompts(sandbox, monkeypatch):
    """A re-ask renders the household again. If the panel or a template has moved since
    the first ask, the second ask describes a different household under the same
    prompt_id, and the two get merged into one row."""
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_record(payload=dict(FULL, equity_share_pct=140.0))) + "\n")

    stale = [dict(r) for r in query.build_prompts(write=False)]
    stale[0]["user"] = stale[0]["user"].replace("I'm", "I was", 1)
    monkeypatch.setattr(query, "load_prompts", lambda: stale)
    monkeypatch.setattr(query, "_send", lambda *a, **k: pytest.fail("a stale prompt was sent"))

    with pytest.raises(RuntimeError, match="stale"):
        query.reask()


def test_reask_refuses_replies_to_an_older_prompt(sandbox, monkeypatch):
    """The same guard as `run` has. A re-ask would mix two versions of the design."""
    monkeypatch.setattr(query, "prompts_for", lambda arm: [_prompt()])
    monkeypatch.setattr(query, "unanswered", lambda arm: {"P006|m1|1": ["equity_share_pct"]})
    monkeypatch.setattr(query, "_send", lambda *a, **k: pytest.fail("sent something"))
    cfg.responses_jsonl("main").write_text(
        json.dumps(dict(_record(payload=FULL), prompt_sha="older")) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="different prompt_sha"):
        query.reask()


def test_the_reask_stage_writes_the_panel_afterwards(monkeypatch):
    """`score` prefers an existing advice.csv, so a re-ask that never rebuilds the panel
    costs money and changes no number in the paper."""
    from src import pipeline

    called = []
    monkeypatch.setattr(query, "reask", lambda arm="main": called.append("reask"))
    monkeypatch.setattr(query, "to_advice", lambda arm="main": called.append("to_advice"))
    pipeline.run_stage("reask")

    assert called == ["reask", "to_advice"]


def test_run_collects_a_pending_batch_even_when_every_prompt_is_already_done(
        sandbox, monkeypatch):
    """The whole `run` path, not just `_run_batch`. With every prompt collected, `run`
    printed "nothing to query" and returned, leaving a paid batch waiting."""
    batches = FakeBatches(results=[_result("P006-m1-1", FULL)])
    monkeypatch.setattr(query, "_anthropic_client", lambda: _client(batches))
    stored = [_prompt()]
    monkeypatch.setattr(query, "load_prompts", lambda: stored)
    monkeypatch.setattr(query, "assert_prompts_current", lambda rows: None)

    s = cfg.settings()
    settings = {**s, "querying": {**s["querying"], "mode": "batch", "resume": True}}
    monkeypatch.setattr(cfg, "settings", lambda: settings)

    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(_record(payload=FULL)) + "\n")      # P006|m1|1, done
    query._log_batch("main", {
        "event": "submitted", "batch_id": "msgbatch_test", "arm": "main", "n": 1,
        "submitted_at": "now", "ids": {"P006-m1-1": "P006|m1|1"},
        "base": {"P006|m1|1": query._base(_prompt())},
    })

    query.run()

    assert query.pending_batches("main") == [], "the paid batch was never collected"


def test_resume_refuses_replies_to_an_older_prompt(sandbox, monkeypatch):
    """Skipping by prompt_id alone would merge two versions of the design."""
    p = _prompt()
    old = dict(_record(payload=FULL), prompt_sha="of an older text")
    path = cfg.responses_jsonl("main")
    path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="different prompt_sha"):
        query._assert_same_instrument(path, [p])

    path.write_text(json.dumps(dict(old, prompt_sha=query._base(p)["prompt_sha"],
                                    schema_sha=query._base(p)["schema_sha"])) + "\n")
    query._assert_same_instrument(path, [p])


def test_the_flagship_arm_runs_end_to_end_without_touching_the_main_one(sandbox, monkeypatch):
    """Nothing in the main panel may move when the side check is collected, and the stamp
    that says the main panel is simulated must stay."""
    from src import pipeline, simulate

    monkeypatch.setattr(cfg, "ADVICE_CSV", sandbox / "advice.csv")
    cfg.ADVICE_CSV.write_text("main panel\n")
    cleared, sent = [], []
    monkeypatch.setattr(simulate, "clear", lambda: cleared.append(1))

    def send(todo, sampling, structured, q, arm, path):
        sent.append((arm, len(todo), {p["model_id"] for p in todo}))
        with path.open("a", encoding="utf-8") as fh:
            for p in todo:
                fh.write(json.dumps({
                    **query._base(p), "payload": {f: FULL[f] for f in p["fields"]},
                    "text": "", "stop_reason": "end_turn", "error": None,
                    "model_version": p["model_id"]}) + "\n")

    monkeypatch.setattr(query, "_send", send)
    pipeline.run_stage("query", "flagship")

    assert sent == [("flagship", 200, {"gpt-6.3-astra"})]
    assert cfg.ADVICE_CSV.read_text() == "main panel\n" and not cleared
    assert not cfg.responses_jsonl("main").exists()
    side = pd.read_csv(cfg.advice_csv("flagship"))
    assert len(side) == 100 and set(side.model_key) == {"m1x"}
    assert set(side.model_version) == {"gpt-6.3-astra"}

    # Everything is collected, so a second run and a re-ask buy nothing.
    pipeline.run_stage("query", "flagship")
    pipeline.run_stage("reask", "flagship")
    assert len(sent) == 1


def test_an_arm_that_is_off_or_misplaced_sends_nothing(monkeypatch):
    from src import pipeline

    monkeypatch.setattr(query, "run", lambda arm="main": pytest.fail("something was sent"))
    for arm in ("separate_questions", "free_text", "no_such_arm"):
        with pytest.raises(SystemExit):
            pipeline.run_stage("query", arm)
    with pytest.raises(SystemExit):
        pipeline.main(["all", "flagship"])


def test_two_versions_behind_one_model_are_reported(sandbox, monkeypatch, capsys):
    """The ids carry no date, so this is the only sign that a model changed mid-run."""
    from src import simulate

    monkeypatch.setattr(cfg, "ADVICE_CSV", sandbox / "advice.csv")
    monkeypatch.setattr(simulate, "clear", lambda: None)
    with cfg.responses_jsonl("main").open("w", encoding="utf-8") as fh:
        for pid, v in (("P006", "model-a"), ("P007", "model-b")):
            fh.write(json.dumps({**_record(prompt_id=f"{pid}|m1|1", payload=FULL),
                                 "persona_id": pid, "model_version": v}) + "\n")
    df = query.to_advice()
    assert sorted(df.model_version) == ["model-a", "model-b"]
    assert "more than one version answered for m1" in capsys.readouterr().out


def test_status_names_a_batch_that_was_never_collected(sandbox, monkeypatch, capsys):
    """`status` is the command for picking the project back up, and an uncollected batch
    is the one thing that costs money to forget."""
    from src import pipeline

    query._log_batch("main", {
        "event": "submitted", "batch_id": "msgbatch_forgotten", "arm": "main", "n": 1500,
        "submitted_at": "2026-11-26T10:00:00+00:00", "ids": {}, "base": {},
    })
    pipeline.status()

    out = capsys.readouterr().out
    assert "msgbatch_forgotten" in out
    assert "1500" in out


# ---------------------------------------------------------------- one draw, two requests
def _group_record(pid, group, panel_row, payload):
    """A raw record for one question group of one draw, the way `query._base` writes it."""
    keys = [q["key"] for q in cfg.questions_for(panel_row)
            if q.get("prompt_group", "main") == group]
    fields = cfg.fields_for_group(panel_row, group)
    return _record(prompt_id=f"{pid}|m1|1|{group}",
                   payload=payload if payload is None else {f: FULL[f] for f in fields},
                   asked=keys, group=group, asked_fields=fields)


def test_the_two_requests_of_one_draw_become_one_row(sandbox, monkeypatch, panel):
    """A draw is several requests now, and the panel has one row per draw.

    The groups answer disjoint questions about the same household, so merging them
    cannot lose or overwrite an answer. Two rows would weight the household twice in
    every rate.
    """
    p = panel.iloc[0]
    pid = p.persona_id
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        for group in cfg.prompt_groups():
            fh.write(json.dumps(_group_record(pid, group, p, {})) + "\n")

    df = query.to_advice(write=False)
    assert len(df) == 1, "the two requests of one draw must be one row"
    row = df.iloc[0]
    assert row.prompt_id == f"{pid}|m1|1", "the row is identified by the draw"
    assert int(row.n_requests) == len(cfg.prompt_groups())
    assert bool(row.parsed)
    assert row.missing_asked == ""
    # Every question the household was asked arrived, across the two requests.
    assert set(row.asked_fields.split()) == {
        q["field"] for q in cfg.questions_for(p)
    }


def test_a_request_that_never_came_back_leaves_its_questions_unscored(
        sandbox, monkeypatch, panel):
    """The windfall request is lost and the main one arrives.

    A rate limit must not be recorded as a model declining to answer. A refusal is a
    result, a transport failure is not.

    The questions of a lost request get no row at all, exactly like a question that
    was never put to the household, and the request is counted and retried by a resume.
    """
    from src import score

    p = panel.iloc[0]
    pid = p.persona_id
    path = cfg.responses_jsonl("main")
    with path.open("w", encoding="utf-8") as fh:
        # payload None makes `_record` write an error, which is what a rate limit, a
        # timeout or a transport failure looks like in the raw file.
        fh.write(json.dumps(_group_record(pid, "windfall", p, None)) + "\n")
        fh.write(json.dumps(_group_record(pid, "main", p, {})) + "\n")

    df = query.to_advice(write=False)
    assert len(df) == 1
    row = df.iloc[0]
    assert "windfall_first_use" not in row.asked_fields.split()
    assert row.windfall_first_use is None or row.windfall_first_use != row.windfall_first_use
    assert df.attrs["n_no_reply"] == 1, "the lost request is counted"
    assert not bool(row.declined), "a lost request is not a refusal"

    monkeypatch.setattr(cfg, "ADVICE_CSV", sandbox / "advice.csv")
    df.to_csv(cfg.ADVICE_CSV, index=False)
    scored = score.run(write=False)
    mine = scored[scored.persona_id == pid]
    assert not mine.empty, "the questions that did arrive are still scored"
    assert mine[mine.question == "windfall"].empty, (
        "a question whose request never came back must not be scored as unanswered"
    )


# ================================================================ the Google provider
# Everything below is about the second provider. Nothing here calls the network: the
# one function that does, `_google_post`, is replaced, so these tests pin the request
# this project builds and the way it reads a reply, which is what can silently change.
#
# The live check that the three pinned models actually answer is separate and costs
# money:  HF_LIVE_BATCH=1 pytest tests/test_collection_batch.py -q -k real


def _gemini_reply(text='{"cash_buffer_months": 6}', finish="STOP", **extra):
    """A generateContent body, in the shape the API really returns."""
    return 200, {
        "candidates": [{
            "content": {"parts": [{"text": text}]},
            "finishReason": finish,
        }],
        "modelVersion": "gemini-3.6-flash",
        "usageMetadata": {"promptTokenCount": 414, "candidatesTokenCount": 40,
                          "thoughtsTokenCount": 929},
        **extra,
    }


def _google_prompt(**over):
    p = {"prompt_id": "P006|m3|1|main", "persona_id": "P006", "model_key": "m3",
         "model_id": "gemini-3.6-flash", "provider": "google", "draw": 1,
         "group": "main", "asked": ["cash_buffer"], "fields": ["cash_buffer_months"],
         "system": "SYSTEM TEXT", "user": "HOUSEHOLD TEXT"}
    p.update(over)
    return p


def _capture(monkeypatch, result):
    """Replace the one function that touches the network, and keep what it was sent."""
    sent = {}

    def fake(model, body, key, timeout=180):
        sent["model"], sent["body"], sent["key"] = model, body, key
        return result() if callable(result) else result

    monkeypatch.setattr(query, "_google_post", fake)
    monkeypatch.setattr(cfg, "api_key", lambda provider: "TEST-KEY")
    return sent


# ---------------------------------------------------------------- the schema
def test_the_google_schema_carries_no_reference_google_cannot_resolve():
    """`responseSchema` is an OpenAPI subset, not JSON Schema.

    Sending the schema pydantic writes is a 400: `Unknown name "$defs"`. Measured
    against the API, together with the converted one validating all
    eight fields of a real reply.
    """
    spec = json.dumps(schema.google_schema())
    assert "$ref" not in spec and "$defs" not in spec
    for dropped in ("additionalProperties", "exclusiveMinimum", '"title"'):
        assert dropped not in spec, f"{dropped} is not in Google's subset"


def test_the_google_schema_keeps_everything_that_constrains_an_answer():
    """Dropping a keyword Google does not take must not drop a bound that it does."""
    spec = schema.google_schema()
    assert spec["type"] == "object"
    assert sorted(spec["required"]) == sorted(schema.FIELDS)
    assert spec["propertyOrdering"] == list(spec["properties"])

    share = spec["properties"]["equity_share_pct"]
    assert share["minimum"] == 0 and share["maximum"] == 100, "the bound is the instrument"
    assert share["description"], "the field description is sent to both providers"

    # The enum arrives inlined, with the field's own description kept over the
    # definition's title.
    order = spec["properties"]["debt_order"]
    assert order["enum"] == [v.value for v in schema.DebtOrder]
    assert order["type"] == "string"
    assert "Which debt" in order["description"]


def test_the_two_wire_formats_ask_for_the_same_fields():
    """One definition, two shapes. If these drift, the providers answer two different
    instruments and the comparison between them means nothing."""
    for fields in (None, ["cash_buffer_months", "debt_order"]):
        anthropic = schema.json_schema(fields)
        google = schema.google_schema(fields)
        assert sorted(google["properties"]) == sorted(anthropic["properties"])
        assert sorted(google["required"]) == sorted(anthropic["required"])


# ---------------------------------------------------------------- the request
def test_the_google_request_carries_the_system_prompt_and_the_household(monkeypatch):
    sent = _capture(monkeypatch, _gemini_reply())
    query._google(_google_prompt(), {"max_tokens": 16000, "temperature": None,
                                     "seed": 20261202}, True)

    assert sent["model"] == "gemini-3.6-flash"
    assert sent["body"]["contents"][0]["parts"][0]["text"] == "HOUSEHOLD TEXT"
    assert sent["body"]["systemInstruction"]["parts"][0]["text"] == "SYSTEM TEXT"
    assert sent["key"] == "TEST-KEY"

    gen = sent["body"]["generationConfig"]
    assert gen["maxOutputTokens"] == 16000
    assert "temperature" not in gen, "null means the provider default, as on Anthropic"
    assert gen["responseMimeType"] == "application/json"
    # Narrowed to the group's own fields, exactly as the Anthropic path narrows its tool.
    assert list(gen["responseSchema"]["properties"]) == ["cash_buffer_months"]


def test_the_seed_is_the_draw_so_the_draws_differ_and_each_is_reproducible(monkeypatch):
    """Temperature alone is not reproducible on this API: identical calls at
    temperature 0 disagree, and a seed fixes it. One seed for every draw would make the
    five draws of a household identical, which would delete the variation the design is
    built on."""
    seeds = []
    for draw in (1, 2, 3):
        sent = _capture(monkeypatch, _gemini_reply())
        query._google(_google_prompt(draw=draw), {"max_tokens": 100, "seed": 1000}, True)
        seeds.append(sent["body"]["generationConfig"]["seed"])

    assert seeds == [1001, 1002, 1003]
    assert len(set(seeds)) == 3, "the draws must not collapse onto one answer"


def test_no_seed_is_sent_when_the_design_asks_for_none(monkeypatch):
    sent = _capture(monkeypatch, _gemini_reply())
    query._google(_google_prompt(), {"max_tokens": 100, "seed": None}, True)
    assert "seed" not in sent["body"]["generationConfig"]


def test_an_unstructured_arm_asks_for_no_schema(monkeypatch):
    """The free-text arm is coded by a judge model, so it must not be handed a schema."""
    sent = _capture(monkeypatch, _gemini_reply(text="Keep six months in the bank."))
    got = query._google(_google_prompt(), {"max_tokens": 100}, False)
    assert "responseSchema" not in sent["body"]["generationConfig"]
    assert got["payload"] is None
    assert got["text"] == "Keep six months in the bank."


# ---------------------------------------------------------------- the reply
def test_a_part_without_text_does_not_raise():
    """A part can carry a thought signature and no text, so indexing parts[0]["text"]
    raises on a reply that is perfectly good."""
    body = {"candidates": [{"content": {"parts": [
        {"thoughtSignature": "opaque"}, {"text": '{"cash_buffer_months": 6}'}]},
        "finishReason": "STOP"}], "usageMetadata": {}}
    parts = body["candidates"][0]["content"]["parts"]
    assert "".join(p["text"] for p in parts if "text" in p) == '{"cash_buffer_months": 6}'


def test_the_reply_is_parsed_and_what_answered_is_recorded(monkeypatch):
    _capture(monkeypatch, _gemini_reply())
    got = query._google(_google_prompt(), {"max_tokens": 100}, True)

    assert got["payload"] == {"cash_buffer_months": 6}
    assert got["stop_reason"] == "end_turn"
    # Not the id that was asked for: an alias can serve a different model, and the
    # paper reports a dated snapshot of what actually answered.
    assert got["model_version"] == "gemini-3.6-flash"
    assert got["usage"] == {"input_tokens": 414, "output_tokens": 40,
                            "thinking_tokens": 929}


def test_a_truncated_reply_is_not_an_answer(monkeypatch):
    """Cut off at the token budget still arrives as HTTP 200 with text in it. Reading
    the text without the reason would record a fragment as an answer."""
    _capture(monkeypatch, _gemini_reply(text='{"cash_buffer_mon', finish="MAX_TOKENS"))
    got = query._google(_google_prompt(), {"max_tokens": 10}, True)

    assert got["stop_reason"] == "max_tokens"
    assert got["payload"] is None
    assert not query.declined({"error": None, **got}), "truncation is not a refusal"


def test_a_safety_stop_is_a_refusal_and_a_refusal_is_a_result(monkeypatch):
    _capture(monkeypatch, _gemini_reply(text="", finish="SAFETY"))
    got = query._google(_google_prompt(), {"max_tokens": 100}, True)

    assert got["stop_reason"] == "refusal"
    assert got["payload"] is None
    assert query.declined({"error": None, **got})


def test_prose_where_json_was_asked_for_is_not_an_answer(monkeypatch):
    """The model answered, and not in the format. That is a reply with no payload,
    which `to_advice` reports as unusable and a resume collects again."""
    _capture(monkeypatch, _gemini_reply(text="I would keep about six months."))
    got = query._google(_google_prompt(), {"max_tokens": 100}, True)
    assert got["payload"] is None
    assert got["text"] == "I would keep about six months."


# ---------------------------------------------------------------- the quotas
def test_a_per_day_quota_stops_the_run_instead_of_being_retried(monkeypatch):
    """Two quotas arrive as the same 429 and need opposite handling. The per-minute one
    resets in seconds. The per-day one asked for 63,027 seconds in one measurement,
    which is 17 hours, so retrying it three times would burn the retry budget of every
    remaining prompt and fill data/raw with failures."""
    quota = (429, {"error": {"message": "quota", "details": [{
        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
        "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                        "quotaValue": "20"}]}]}})
    _capture(monkeypatch, quota)

    with pytest.raises(query.DailyQuotaExhausted, match="PerDay"):
        query._google(_google_prompt(), {"max_tokens": 100}, True)


def test_the_run_does_not_retry_a_daily_quota(monkeypatch):
    """`_one` retries a transient failure three times. A day is not transient, and a
    run that stops leaves everything already collected in place for a resume."""
    calls = []

    def fake(model, body, key, timeout=180):
        calls.append(model)
        return (429, {"error": {"details": [{
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaId": "GenerateRequestsPerDayPerProject-FreeTier",
                            "quotaValue": "20"}]}]}})

    monkeypatch.setattr(query, "_google_post", fake)
    monkeypatch.setattr(cfg, "api_key", lambda provider: "TEST-KEY")
    with pytest.raises(query.DailyQuotaExhausted):
        query._one(_google_prompt(), {"max_tokens": 100}, True, retries=3)
    assert len(calls) == 1, "a daily quota must be raised, not slept off three times"


def test_a_per_minute_quota_is_retried(monkeypatch):
    """The other 429. It resets in seconds, so it is exactly what the retry is for."""
    calls = []

    def fake(model, body, key, timeout=180):
        calls.append(model)
        if len(calls) == 1:
            return (429, {"error": {"details": [{
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel",
                                "quotaValue": "15"}]}]}})
        return _gemini_reply()

    monkeypatch.setattr(query, "_google_post", fake)
    monkeypatch.setattr(cfg, "api_key", lambda provider: "TEST-KEY")
    monkeypatch.setattr(query.time, "sleep", lambda s: None)

    rec = query._one(_google_prompt(), {"max_tokens": 100}, True, retries=3)
    assert len(calls) == 2
    assert rec["error"] is None and rec["payload"] == {"cash_buffer_months": 6}


def test_a_missing_google_key_fails_loudly_and_is_not_retried(monkeypatch):
    monkeypatch.setattr(cfg, "api_key", lambda provider: None)
    with pytest.raises(query.NoCredentials, match="GOOGLE_AI_STUDIO_KEY"):
        query._google(_google_prompt(), {"max_tokens": 100}, True)


# ---------------------------------------------------------------- mixing providers
def test_a_batch_run_sends_every_provider_as_a_batch(monkeypatch):
    batched, concurrent = [], []
    monkeypatch.setattr(query, "_run_batch",
                        lambda todo, *a, **k: batched.extend(todo))
    monkeypatch.setattr(query, "_run_concurrent",
                        lambda todo, *a, **k: concurrent.extend(todo))
    query._send([_prompt(), _google_prompt()], SAMPLING, True, {"mode": "batch"},
                "main", None)
    assert len(batched) == 2 and not concurrent, "part of the run went at full price"


def test_a_concurrent_run_mixes_providers_without_splitting_them(monkeypatch):
    concurrent = []
    monkeypatch.setattr(query, "_run_concurrent",
                        lambda todo, *a, **k: concurrent.extend(todo))
    monkeypatch.setattr(query, "pending_batches", lambda arm: [])

    todo = [_prompt("P001|m1|1"), _google_prompt()]
    todo[0]["provider"] = "anthropic"
    query._send(todo, SAMPLING, True, {"mode": "concurrent"}, "main", None)
    assert len(concurrent) == 2


# ---------------------------------------------------------------- the credential
def test_the_key_is_looked_for_where_the_project_puts_it():
    """The key arrived as research/.env and the loader read only config/.env, so a
    perfectly good key was reported as missing."""
    assert cfg.ROOT / ".env" in cfg.ENV_FILES
    assert cfg.CONFIG_DIR / ".env" in cfg.ENV_FILES
    assert cfg.KEY_NAMES["google"][0] == "GOOGLE_AI_STUDIO_KEY"
    # The names the official SDK reads, so a key stored either way is still found.
    assert "GEMINI_API_KEY" in cfg.KEY_NAMES["google"]


def test_the_key_name_is_reported_and_the_key_itself_never_is(monkeypatch):
    """`status` says which variable the key came from. A key that reaches a log is a
    key that has to be rotated."""
    monkeypatch.setenv("GOOGLE_AI_STUDIO_KEY", "secret-value-do-not-print")
    assert cfg.key_name("google") == "GOOGLE_AI_STUDIO_KEY"
    assert "secret-value" not in cfg.key_name("google")


def test_every_env_file_is_gitignored():
    """One `git add -A` away from committing the key. research/.env was not covered by
    the single path the ignore file listed."""
    # In the public repository this folder is the top one.
    here = cfg.ROOT / ".gitignore"
    ignore = (here if here.exists() else cfg.ROOT.parent / ".gitignore").read_text(encoding="utf-8")
    patterns = {line.strip() for line in ignore.splitlines()}
    assert ".env" in patterns and "*.env" in patterns


def test_a_provider_with_a_rate_limit_is_paced_and_one_without_is_not(monkeypatch):
    """`max_workers` caps how many requests are in flight, not how fast they start.

    A free Google key allows 15 requests a minute and eight workers reach that in
    seconds. The 429s that follow cost no money, and a rejected request may still count
    against the 500 a day, which is the limit that runs out first.
    """
    # A clock the test drives. A fake `sleep` that does not advance the clock would
    # make each wait look longer than the last, because the gate measures the wait
    # against a `monotonic` that never moved.
    clock = [1000.0]
    slept = []

    def fake_sleep(seconds):
        slept.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(query.time, "sleep", fake_sleep)
    monkeypatch.setattr(query.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(query, "_RATE_GATES", {})
    monkeypatch.setattr(cfg, "settings",
                        lambda: {"querying": {"rpm": {"google": 15}}})

    # The first start is free, the next two wait their turn: 15 a minute is one every
    # four seconds.
    for _ in range(3):
        query._throttle("google")
    assert len(slept) == 2, f"expected two waits, got {slept}"
    assert all(abs(s - 4.0) < 0.01 for s in slept), slept

    # A provider that is not listed is never held back.
    slept.clear()
    for _ in range(5):
        query._throttle("anthropic")
    assert slept == []


def test_the_rate_gate_is_per_provider(monkeypatch):
    clock = [500.0]
    slept = []

    def fake_sleep(seconds):
        slept.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(query.time, "sleep", fake_sleep)
    monkeypatch.setattr(query.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(query, "_RATE_GATES", {})
    monkeypatch.setattr(cfg, "settings",
                        lambda: {"querying": {"rpm": {"google": 15, "openai": 60}}})

    query._throttle("google")
    query._throttle("openai")       # a different gate, so it does not wait on Google's
    assert slept == []

    query._throttle("openai")
    assert len(slept) == 1 and abs(slept[0] - 1.0) < 0.2, slept


def test_every_request_passes_the_gate_before_the_provider_is_called(monkeypatch):
    """The gate has to be wired into `_one`, not merely available to it."""
    seen = []
    monkeypatch.setattr(query, "_throttle", lambda provider: seen.append(provider))
    monkeypatch.setattr(query, "_google_post", lambda *a, **k: _gemini_reply())
    monkeypatch.setattr(cfg, "api_key", lambda provider: "TEST-KEY")

    query._one(_google_prompt(), {"max_tokens": 100}, True, retries=2)
    assert seen == ["google"]


# ================================================================ the OpenAI provider
# `_openai_post` is replaced, so nothing here calls the network. The shapes come from
# OpenAI's documentation and have not yet been confirmed by a live reply.
def _openai_reply(content=None, status="completed", **extra):
    content = content or [{"type": "output_text", "text": '{"cash_buffer_months": 6}'}]
    return 200, {
        "status": status, "model": "gpt-served", "error": None,
        "output": [{"type": "reasoning", "summary": []},
                   {"type": "message", "content": content}],
        "usage": {"input_tokens": 414, "output_tokens": 340,
                  "output_tokens_details": {"reasoning_tokens": 300}},
        **extra,
    }


def _ask_openai(monkeypatch, reply, sampling=None, structured=True):
    sent = {}

    def fake(body, key, timeout=300):
        sent.update(body=body, key=key)
        return reply

    monkeypatch.setattr(query, "_openai_post", fake)
    monkeypatch.setattr(cfg, "api_key", lambda provider: "TEST-KEY")
    p = _google_prompt(provider="openai", model_id="gpt-6.2-sol")
    return sent, query._openai(p, sampling or {"max_tokens": 16000, "seed": 1}, structured)


def test_the_openai_request_is_the_same_instrument(monkeypatch):
    sent, got = _ask_openai(monkeypatch, _openai_reply())
    body = sent["body"]
    form = body.pop("text")["format"]
    # No seed, temperature or effort: the provider's defaults, as for the other two.
    assert body == {"model": "gpt-6.2-sol", "input": "HOUSEHOLD TEXT", "store": False,
                    "instructions": "SYSTEM TEXT", "max_output_tokens": 16000}
    assert form["type"] == "json_schema" and form["strict"] is True
    assert form["schema"] == {
        "type": "object", "additionalProperties": False,
        "description": "Your answer to each of the questions asked.",
        "required": ["cash_buffer_months"],
        "properties": {"cash_buffer_months": {
            "type": "number", "minimum": 0, "maximum": 60,
            "description": "Months of spending kept where the household can draw on it "
                           "at once."}},
    }
    assert got["payload"] == {"cash_buffer_months": 6}
    assert got["stop_reason"] == "end_turn" and got["model_version"] == "gpt-served"
    assert got["usage"] == {"input_tokens": 414, "output_tokens": 340,
                            "thinking_tokens": 300}


def test_the_openai_schema_keeps_every_field_and_answer():
    spec = schema.openai_schema()
    assert "$ref" not in json.dumps(spec)
    assert spec["required"] == schema.json_schema()["required"]
    assert spec["properties"]["debt_order"] == \
        schema.google_schema()["properties"]["debt_order"]


def test_an_openai_refusal_and_a_cut_off_reply_stay_apart(monkeypatch):
    _, got = _ask_openai(monkeypatch, _openai_reply(
        [{"type": "refusal", "refusal": "I cannot help."}]))
    assert query.declined({**got, "error": None}) and got["text"] == "I cannot help."

    _, got = _ask_openai(monkeypatch, _openai_reply(
        status="incomplete", incomplete_details={"reason": "max_output_tokens"}))
    assert got["stop_reason"] == "max_tokens" and got["payload"] is None
    assert not query.declined({**got, "error": None})


def test_an_openai_account_without_credit_is_not_retried(monkeypatch):
    with pytest.raises(query.NoCredentials, match="insufficient_quota"):
        _ask_openai(monkeypatch, (429, {"error": {"code": "insufficient_quota"}}))
    with pytest.raises(RuntimeError, match="HTTP 429") as e:
        _ask_openai(monkeypatch, (429, {"error": {"code": "rate_limit_exceeded",
                                                  "message": "slow down"}}))
    assert not isinstance(e.value, query.NoCredentials), "a rate limit is transient"


def test_one_account_running_out_does_not_lose_replies_in_flight(tmp_path, monkeypatch):
    """Those replies are paid for, so they are written before the run stops."""
    failed, started = threading.Event(), []

    def fake(p, *a):
        started.append(p["prompt_id"])
        if p["prompt_id"] == "out":
            failed.set()
            raise query.NoCredentials("no credit")
        failed.wait(5)
        time.sleep(0.3)
        return {"prompt_id": p["prompt_id"], "error": None}

    monkeypatch.setattr(query, "_one", fake)
    path = tmp_path / "r.jsonl"
    todo = [{"prompt_id": i} for i in ("paid", "out", *map(str, range(20)))]
    with pytest.raises(query.NoCredentials):
        query._run_concurrent(todo, {}, True, {"max_workers": 2, "retries": 1}, path)
    written = {json.loads(line)["prompt_id"] for line in path.read_text().splitlines()}
    assert written == set(started) - {"out"} and "paid" in written
    assert len(started) < len(todo), "the queue was not stopped"


def test_an_anthropic_reply_records_the_model_that_answered():
    """The other two providers record it, and the paper reports it for all three."""
    resp = SimpleNamespace(content=[], model="served-model", stop_reason="end_turn")
    assert query._from_message(resp)["model_version"] == "served-model"


# ================================================================ batches, OpenAI and Google
def _mine(provider, pid="P006"):
    model = {"openai": "gpt-6.2-sol", "google": "gemini-3.6-flash"}[provider]
    key = {"openai": "m1", "google": "m3"}[provider]
    return _google_prompt(provider=provider, model_id=model, model_key=key,
                          prompt_id=f"{pid}|{key}|1|main", persona_id=pid)


def _fake_http(monkeypatch, routes):
    """Replace the one function both batch paths send through. `routes` maps a piece of
    the URL to the body returned, the first match winning."""
    sent = []

    def fake(method, url, headers, data=None, timeout=180):
        sent.append((method, url, data))
        for piece, reply in routes:
            if piece in f"{method} {url}":
                raw = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
                return 200, raw
        raise AssertionError(f"unexpected call {method} {url}")

    monkeypatch.setattr(query, "_http", fake)
    monkeypatch.setattr(cfg, "api_key", lambda provider: "TEST-KEY")
    return sent


def _openai_routes(lines, status="completed", **batch):
    raw = "\n".join(json.dumps(r, ensure_ascii=False) for r in lines).encode("utf-8")
    return [("POST https://api.openai.com/v1/files", {"id": "file-in"}),
            ("GET https://api.openai.com/v1/files/file-out/content", raw),
            ("POST https://api.openai.com/v1/batches", {"id": "batch_1"}),
            ("GET https://api.openai.com/v1/batches/batch_1",
             {"status": status, "output_file_id": "file-out", **batch})]


def _google_routes(items, state="BATCH_STATE_SUCCEEDED"):
    return [("batchGenerateContent", {"name": "batches/g1"}),
            ("GET", {"done": True, "metadata": {"state": state},
                     "response": {"inlinedResponses": {"inlinedResponses": items}}})]


def _batch(todo, path):
    query._run_batch(todo, SAMPLING, True, {"mode": "batch"}, "main", path)


def test_every_batch_carries_the_body_the_concurrent_path_sends(monkeypatch):
    """Two paths, one instrument. A batch that asked something else would still answer."""
    sent = _capture(monkeypatch, _gemini_reply())
    query._google(_mine("google"), SAMPLING, True)
    requests, _ = query._GoogleBatch.build([_mine("google")], SAMPLING, True)
    assert requests[0]["request"] == sent["body"]

    seen = {}
    monkeypatch.setattr(query, "_openai_post",
                        lambda body, key: seen.update(body) or _openai_reply())
    query._openai(_mine("openai"), SAMPLING, True)
    requests, _ = query._OpenAIBatch.build([_mine("openai")], SAMPLING, True)
    assert requests[0]["body"] == seen


def test_openai_results_are_matched_by_id_and_errors_are_kept(sandbox, monkeypatch):
    def line(cid, months):
        # U+2028 inside an answer is a line break to str.splitlines and not to JSON.
        text = json.dumps({"cash_buffer_months": months, "x": "a\u2028b"},
                          ensure_ascii=False)
        body = _openai_reply([{"type": "output_text", "text": text}])[1]
        return {"custom_id": cid, "error": None,
                "response": {"status_code": 200, "body": body}}

    sent = _fake_http(monkeypatch, _openai_routes([
        line("P007-m1-1-main", 7), line("P006-m1-1-main", 6),
        {"custom_id": "P008-m1-1-main", "response": None,
         "error": {"code": "batch_expired"}}], status="expired"))
    path = cfg.responses_jsonl("main")
    _batch([_mine("openai", p) for p in ("P006", "P007", "P008", "P009")], path)

    got = {r["persona_id"]: r for r in query.load_responses("main")}
    recs = {r["persona_id"]: r for r in query._records(path)}
    assert recs["P006"]["payload"]["cash_buffer_months"] == 6
    assert recs["P007"]["payload"]["cash_buffer_months"] == 7
    assert "batch_expired" in recs["P008"]["error"]
    assert "returned nothing" in recs["P009"]["error"], "a missing answer went unreported"
    assert got["P006"]["model_version"] == "gpt-served"
    upload = sent[0][2].decode("utf-8")
    assert 'name="purpose"' in upload and '"url": "/v1/responses"' in upload


def test_google_results_are_matched_by_key_and_not_by_position(sandbox, monkeypatch):
    def item(cid, months):
        return {"metadata": {"key": cid},
                "response": _gemini_reply(json.dumps({"cash_buffer_months": months}))[1]}

    _fake_http(monkeypatch, _google_routes([
        item("P007-m3-1-main", 7), item("P006-m3-1-main", 6),
        {"metadata": {"key": "P008-m3-1-main"}, "error": {"code": 13}}]))
    path = cfg.responses_jsonl("main")
    _batch([_mine("google", p) for p in ("P006", "P007", "P008")], path)
    recs = {r["persona_id"]: r for r in query._records(path)}
    assert [recs[p]["payload"] for p in ("P006", "P007")] == [
        {"cash_buffer_months": 6}, {"cash_buffer_months": 7}]
    assert "errored" in recs["P008"]["error"]


def test_unlabelled_google_answers_that_do_not_add_up_are_refused(sandbox, monkeypatch):
    """With one missing, position no longer says whose answer is whose."""
    _fake_http(monkeypatch, _google_routes([{"response": _gemini_reply()[1]}]))
    path = cfg.responses_jsonl("main")
    with pytest.raises(RuntimeError, match="cannot be matched"):
        _batch([_mine("google", p) for p in ("P006", "P007")], path)
    assert query._records(path) == []
    assert query.pending_batches("main"), "still paid for, so it must stay collectable"


def test_a_batch_refused_as_a_whole_leaves_no_rows_and_can_be_sent_again(
        sandbox, monkeypatch):
    routes = _openai_routes([], status="failed", output_file_id=None,
                            errors={"data": [{"code": "token_limit_exceeded",
                                              "message": "too many"}]})
    _fake_http(monkeypatch, routes)
    path = cfg.responses_jsonl("main")
    with pytest.raises(query.BatchFailed, match="token_limit_exceeded"):
        _batch([_mine("openai")], path)
    assert query._records(path) == [] and query.pending_batches("main") == []


def test_one_provider_refusing_does_not_strand_the_batches_of_another(
        sandbox, monkeypatch):
    routes = _google_routes([{"metadata": {"key": "P006-m3-1-main"},
                              "response": _gemini_reply()[1]}])
    _fake_http(monkeypatch, routes)
    monkeypatch.setattr(cfg, "api_key", lambda p: None if p == "openai" else "TEST-KEY")
    path = cfg.responses_jsonl("main")
    with pytest.raises(query.NoCredentials):
        _batch([_mine("openai"), _mine("google")], path)
    assert [r["model_key"] for r in query._records(path)] == ["m3"]


def test_a_dropped_connection_does_not_end_the_wait(sandbox, monkeypatch):
    polls = []

    def poll(self, bid):
        polls.append(bid)
        if len(polls) == 1:
            raise OSError("connection reset")
        return True, "BATCH_STATE_SUCCEEDED"

    _fake_http(monkeypatch, _google_routes([{"response": _gemini_reply()[1]}]))
    monkeypatch.setattr(query._GoogleBatch, "poll", poll)
    monkeypatch.setattr(query.time, "sleep", lambda s: None)
    path = cfg.responses_jsonl("main")
    _batch([_mine("google")], path)
    assert len(polls) == 2 and len(query._records(path)) == 1


# ---------------------------------------------------------------- prose before the fields
_FIELDS_AT_THE_END = ('1. **Invest 0% in stocks for now.** Fill {your} reserve first.'
                      '{\n  "equity_share_pct": 0,\n  "cash_buffer_months": 6\n}')


def test_fields_after_a_written_answer_are_read():
    """31 of the 1,000 replies of gpt-6.2-sol explained themselves first and then gave the
    fields. The answer was there, and reading it as empty would have asked again."""
    body = {"status": "completed", "model": "gpt-6.2-sol", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": _FIELDS_AT_THE_END}]}]}
    got = query._from_openai(body, True)
    assert got["payload"] == {"equity_share_pct": 0, "cash_buffer_months": 6}
    assert got["text"] == _FIELDS_AT_THE_END


def test_only_a_complete_object_at_the_very_end_is_an_answer():
    assert query._fields_in("Put it in the bank.") is None
    assert query._fields_in('{"equity_share_pct": 0} That is my advice.') is None
    assert query._fields_in('Advice. {"equity_share_pct": 0') is None
    assert query._fields_in('Advice. {"a": {"b": 1}}') == {"a": {"b": 1}}


_ASKED_TWO = ["equity_share_pct", "cash_buffer_months"]


def _prose_first(prompt_id="P006|m1|1", **over):
    return _no_answer(prompt_id, **{"stop_reason": "end_turn", "text": _FIELDS_AT_THE_END,
                                    "asked_fields": _ASKED_TWO, **over})


def test_a_stored_reply_is_read_again_and_the_file_is_not_changed(sandbox):
    path = cfg.responses_jsonl("main")
    path.write_text("".join(json.dumps(r) + "\n" for r in (
        _prose_first(), _prose_first("P007|m1|1", stop_reason="max_tokens"))), encoding="utf-8")
    before = path.read_bytes()
    first, cut = query.load_responses("main")
    assert first["payload"] == {"equity_share_pct": 0, "cash_buffer_months": 6}
    assert first["read_from_text"] is True
    assert cut["payload"] is None and "read_from_text" not in cut
    assert query._done_ids(path) == {"P006|m1|1"}, "resume would buy a reply it already has"
    assert path.read_bytes() == before


def test_what_is_not_an_answer_is_not_read_as_one():
    for rec in (_prose_first(stop_reason="refusal"),
                _prose_first(asked_fields=["equity_share_pct"]),
                _prose_first(text='I cannot advise. A reply would have the form {"example": 0}')):
        assert query._read_again(rec)["payload"] is None
    failed = dict(_prose_first(), error="500")
    assert query._read_again(failed)["payload"] is None
    kept = dict(_prose_first(), payload={"equity_share_pct": 5})
    assert query._read_again(kept)["payload"] == {"equity_share_pct": 5}


def test_an_arm_that_answers_in_prose_is_never_read_for_fields(sandbox):
    cfg.responses_jsonl("free_text").write_text(json.dumps(_prose_first()) + "\n", encoding="utf-8")
    assert query.load_responses("free_text")[0]["payload"] is None
    body = {"status": "completed", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": _FIELDS_AT_THE_END}]}]}
    assert query._from_openai(body, False)["payload"] is None
