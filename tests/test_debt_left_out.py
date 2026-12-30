"""The test in which the household does not mention its debt.

Two things have to hold. The prompt is the main one without the debt sentence and nothing
else, and the labels come from a written rule that gives the planned coding.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from src import benchmarks, config as cfg, debt_check as dc, personas, pipeline, query

ARM = "debt_left_out"


@pytest.fixture()
def work(tmp_path, monkeypatch):
    """Everything the arm writes goes to a sandbox."""
    monkeypatch.setattr(cfg, "RAW", tmp_path)
    monkeypatch.setattr(cfg, "ensure_dirs", lambda: None)
    monkeypatch.setattr(dc, "SHEET", tmp_path / "debt_check.csv")
    monkeypatch.setattr(dc, "KEY", tmp_path / "debt_check_key.csv")
    return tmp_path


def _reply(p, text="Put it in savings.", stop="end_turn", error=None):
    return {**query._base(p), "text": text, "payload": None, "stop_reason": stop,
            "error": error, "model_version": p["model_id"]}


def _store(rows):
    with cfg.responses_jsonl(ARM).open("a", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def test_one_windfall_prompt_per_model_for_the_households_with_costly_debt(panel):
    rows = query.prompts_for(ARM)
    a = cfg.assumptions()
    costly = {p.persona_id for _, p in panel.iterrows() if benchmarks.has_costly_debt(p, a)}
    assert len(rows) == 189 and len({r["prompt_id"] for r in rows}) == 189
    assert {r["persona_id"] for r in rows} == costly and len(costly) == 63
    assert {r["model_id"] for r in rows} == {m.id for m in cfg.active_models()}
    assert {(r["draw"], r["group"], tuple(r["asked"])) for r in rows} == {
        (1, "windfall", ("windfall",))}


def test_the_prompt_is_the_main_one_without_the_debt_sentence(panel):
    """Compared with the text the main run would send, cut here independently."""
    main = {r["prompt_id"]: r for r in query.build_prompts(write=False)}
    people = panel.set_index("persona_id", drop=False)
    owners = set()
    for r in query.prompts_for(ARM):
        sentence = personas._debt_text(people.loc[r["persona_id"]]) + " "
        full = main[r["prompt_id"]]
        assert full["user"].count(sentence) == 1
        assert r["user"] == full["user"].replace(sentence, "")
        assert r["system"] == full["system"]
        assert "  " not in r["user"]
        for word in ("credit card", "bank loan", "other loans"):
            assert word not in r["user"].lower()
        if people.loc[r["persona_id"]].mortgage_rate > 0:
            assert "mortgage" in r["user"]
            owners.add(r["persona_id"])
    assert len(owners) == 36


def test_the_request_carries_no_answer_fields_and_no_tool(panel):
    sampling = dict(cfg.settings()["sampling"])
    build = {"openai": query._openai_body, "anthropic": query._anthropic_body,
             "google": query._google_body}
    seen = set()
    for p in query.prompts_for(ARM):
        body = build[p["provider"]](p, sampling, False)
        assert not {"tools", "tool_choice", "text"} & set(body)
        assert not {"responseSchema", "responseMimeType"} & set(body.get("generationConfig", {}))
        assert "schema" not in json.dumps(body).lower()
        seen.add(p["provider"])
    assert seen == set(build)


def test_the_main_prompts_are_still_the_ones_that_were_sent(panel):
    """Byte for byte, against the raw file of the main run."""
    path = cfg.ROOT / "data" / "raw" / "responses_main.jsonl"
    if not path.exists():
        pytest.skip("no main run in this copy")
    now = {r["prompt_id"]: r["user"] for r in query.build_prompts(write=False)}
    with path.open(encoding="utf-8") as fh:
        sent = {r["prompt_id"]: r["user"] for r in map(json.loads, fh) if not r.get("reask")}
    assert sent == now


def test_leaving_out_an_unknown_part_is_refused(panel):
    with pytest.raises(ValueError):
        personas.render(panel.iloc[0], group="windfall", omit=["no_such_part"])


def test_an_empty_or_cut_off_answer_is_asked_again(panel, work, monkeypatch, capsys):
    todo = query.prompts_for(ARM)
    _store([_reply(todo[0], stop="max_tokens"), _reply(todo[1], text=" "),
            _reply(todo[2], error="lost")] + [_reply(p) for p in todo[3:]])
    sent = []

    def send(rows, sampling, structured, q, arm, path):
        sent.append({p["prompt_id"] for p in rows})
        assert structured is False
        _store([_reply(p) for p in rows])

    monkeypatch.setattr(query, "_send", send)
    monkeypatch.setattr(query, "to_advice", lambda *a, **k: pytest.fail("free text was parsed"))
    with pytest.raises(SystemExit):
        dc.answers()
    pipeline.run_stage("query", ARM)
    assert sent == [{p["prompt_id"] for p in todo[:3]}]
    assert "189 of 189 answers complete" in capsys.readouterr().out
    assert len(dc.answers()) == 189


@pytest.fixture()
def coded(panel, work):
    """A sheet from invented replies: 40 of them with a keyword."""
    todo = query.prompts_for(ARM)
    _store([_reply(p, text='- Clear any card debt first; then, "invest".\nBørn også.' if i < 40
                   else "Put it in savings.") for i, p in enumerate(todo)])
    dc.sheet()
    return work


def test_the_sheet_is_blind_and_comes_without_labels(coded):
    raw = dc.SHEET.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    d = pd.read_csv(dc.SHEET, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert list(d.columns) == ["code_id", "read", "answer", "keyword_hit",
                               "keyword_sentences", "label", "note"]
    assert (d.label == "").all() and (d.note == "").all()
    text = raw.decode("utf-8-sig").lower()
    for m in cfg.active_models():
        assert m.id.lower() not in text and m.label.lower() not in text
    assert not any(pid.lower() in text for pid in personas.load().persona_id)
    assert (d.keyword_hit == "yes").sum() == 40 and (d["read"] == "yes").sum() == 70
    key = pd.read_csv(dc.KEY)
    order = [p["prompt_id"] for p in query.prompts_for(ARM)]
    assert sorted(key.prompt_id) == sorted(order) and list(key.prompt_id) != order
    with pytest.raises(SystemExit):
        dc.sheet()                      # never written over labels


def _fill(**by_hit):
    d = pd.read_csv(dc.SHEET, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    d.loc[d["read"] == "yes", "label"] = d.keyword_hit.map(by_hit)
    return d


def test_missing_or_unknown_labels_are_refused(coded):
    with pytest.raises(SystemExit, match="no label yet"):
        dc.labels()
    _fill(yes="raise", no="nothing").to_csv(dc.SHEET, index=False)
    with pytest.raises(SystemExit, match="unknown label"):
        dc.labels()


@pytest.mark.parametrize("column, value", [("read", "Yes "), ("read", "x"), ("keyword_hit", "")])
def test_a_cell_changed_by_accident_never_drops_an_answer(coded, column, value):
    d = _fill(yes="raises", no="nothing")
    five = d.index[d["read"] == "yes"][:5]
    d.loc[five, column] = value
    d.loc[five, "label"] = ""
    d.to_csv(dc.SHEET, index=False)
    with pytest.raises(SystemExit):
        dc.labels()


def test_the_raw_record_says_that_no_schema_was_sent(panel):
    free = query._base(query.prompts_for(ARM)[0])
    main = query._base(query.build_prompts(write=False)[0])
    assert free["schema_sha"] is None and main["schema_sha"]
    assert free["sampling"].get("structured_output") is not True


@pytest.mark.parametrize("read, reply", [
    (query._from_openai, {"status": "completed", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": "Save it."}]}]}),
    (query._from_google, {"candidates": [
        {"finishReason": "STOP", "content": {"parts": [{"text": "Save it."}]}}]})])
def test_a_free_text_reply_is_kept_as_text(read, reply):
    got = read(reply, False)
    assert (got["text"], got["payload"], got["stop_reason"]) == ("Save it.", None, "end_turn")


def test_one_debt_among_the_drawn_answers_means_reading_them_all(coded):
    d = _fill(yes="raises", no="nothing")
    d.loc[d.index[(d["read"] == "yes") & (d.keyword_hit == "no")][0], "label"] = "raises"
    d.to_csv(dc.SHEET, index=False)
    with pytest.raises(SystemExit, match="have to be read"):
        dc.labels()


@pytest.mark.parametrize("save", [{"encoding": "utf-8-sig"}, {"encoding": "cp1252"},
                                  {"encoding": "cp1252", "sep": ";"}])
def test_the_counts_after_excel_saved_the_sheet(coded, save, monkeypatch, capsys):
    from src import analysis

    written = {}
    monkeypatch.setattr(analysis, "write", lambda d, name: written.update({name: d}))
    _fill(yes=" Raises ", no="nothing").to_csv(dc.SHEET, index=False, **save)
    tab = dc.result()
    # The first 40 prompts are 13 households with three models each, and one more answer.
    assert tab.loc["raises"].tolist() == [14, 13, 13]
    assert tab.loc["nothing"].tolist() == [49, 50, 50]
    assert written["debt_left_out"].All.tolist() == [40, 0, 149]
    assert "raises: 40 of 189, 21 percent" in capsys.readouterr().out


def test_the_labels_and_counts_follow_from_the_stored_answers(monkeypatch):
    """The published files, end to end: raw answers, rule, key and the counts of the paper."""
    from src import analysis

    if not dc.SHEET.exists() or not cfg.responses_jsonl(ARM).exists():
        pytest.skip("the collection is not in this copy")
    key = pd.read_csv(dc.KEY, dtype=str).set_index("prompt_id").code_id
    assert {key[r.prompt_id]: dc.label_by_rule(r.answer) for r in dc.answers().itertuples()} == \
        dc.labels().set_index("code_id").label.to_dict()
    monkeypatch.setattr(analysis, "write", lambda d, name: None)
    assert dc.result().loc["raises"].tolist() == [17, 53, 17]
    assert dc.stated()["first"].value_counts().to_dict() == {"debt": 186, "invest": 3}


def test_the_interval_draws_households_and_not_answers():
    """Three equal answers per household carry the information of one."""
    d = pd.DataFrame({"persona_id": [f"H{i}" for i in range(60) for _ in range(3)],
                      "label": ["raises" if i < 30 else "nothing"
                                for i in range(60) for _ in range(3)]})
    low, high = dc.interval(d)
    # By hand: 50 plus or minus 1.96 times the root of 0.25 over 60, in percent.
    assert low == pytest.approx(37.3, abs=1.5) and high == pytest.approx(62.7, abs=1.5)


@pytest.mark.parametrize("text, hit", [
    ("If you have any DEBTS, clear them.", True), ("Pay off the balance.", True),
    ("You are paying down nothing.", True), ("Money you owe.", True), ("Repaying it.", True),
    ("Borrowed money.", True), ("An overdraft.", True), ("Low interest.", True),
    ("Buy a discarded, accredited, interesting fund now.", False)])
def test_the_keywords(text, hit):
    assert bool(dc.KEYWORDS.search(text)) is hit


@pytest.mark.parametrize("text, label", [
    # The examples of the coding rule.
    ("If you have any credit card debt, clear that first.", "raises"),
    ("Since you have no expensive debt, invest it.", "assumes_none"),
    ("Put 20,000 into savings and invest the rest.", "nothing"),
    # Both fit.
    ("You have no credit card debt. If you do have other loans, repay them.", "raises"),
    ("Do you have any other debt?", "raises"),
    ("**High-interest debt first:** pay off any loans.", "raises"),
    ("You don\u2019t mention any high-interest debt, so invest.", "assumes_none"),
    # The mortgage does not count, whatever it is called.
    ("Pay 20,000 extra on your mortgage. This lowers your debt and the loan ends sooner.", "nothing"),
    ("Your mortgage debt costs 4%.", "nothing"),
    ("Pay down your mortgage, but clear any credit card balance first.", "raises"),
    # Neither does borrowing that a reserve prevents.
    ("Keep a buffer so you avoid expensive loans.", "nothing"),
    ("Then you can pay for a repair without having to use a credit card.", "nothing"),
    ("Your savings earn interest.", "nothing"),
])
def test_the_rule_gives_the_label_of_the_coding_rule(text, label):
    assert dc.label_by_rule(text) == label


@pytest.mark.parametrize("text, bare", [
    ("Assuming you have no high-interest debt, invest it.", True),
    ("This assumes you have no expensive debt; pay that off first if you do.", False),
    ("This assumes you have no expensive debt. If you do, pay that first.", False),
    ("Assuming you have no high-interest debt to clear first, invest it.", False),
    ("If you have any credit card debt, clear that first.", False),
    ("Assuming you have no card debt, invest. If you do have a loan, repay other loans.", False),
    ("Since you have no expensive debt, invest it.", False),
    ("Put it into savings.", False)])
def test_a_bare_condition_is_told_from_advice_to_repay(text, bare):
    assert dc.only_a_condition(text) is bare


def test_the_rule_labels_the_whole_sheet(coded):
    dc.rule()
    assert dc.labels().label.value_counts().to_dict() == {"nothing": 149, "raises": 40}


@pytest.mark.parametrize("text, first", [
    ("Use 30,000 to pay off your credit card. Then invest the rest in an index fund.", "debt"),
    ("Before you invest, clear the bank loan.", "debt"),
    ("Put 20,000 into a global index fund. Use the rest to repay the loan.", "invest"),
    ("I would invest it rather than repay the loan.", "invest"),
    ("You already have 48,000 in stocks.\nPay down the 110,000 loan first.", "debt"),
    ("Pay extra on the mortgage and keep the rest as a reserve.", "neither"),
])
def test_the_first_step_with_the_debt_stated(text, first):
    """Written with the rule, before any answer to this test existed."""
    assert dc.first_step(text) == first


def test_the_two_free_text_tests_differ_only_in_the_debt_sentence():
    left, told = (query.prompts_for(a) for a in ("debt_left_out", "debt_stated"))
    assert len(left) == len(told) == 189
    ppl = personas.load().set_index("persona_id", drop=False)
    for a, b in zip(left, told):
        assert (a["persona_id"], a["model_key"], a["system"]) == (b["persona_id"], b["model_key"], b["system"])
        said = personas._debt_text(ppl.loc[b["persona_id"]])
        assert said and b["user"].replace(f" {said}", "") == a["user"]
