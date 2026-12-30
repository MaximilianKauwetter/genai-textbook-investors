"""The test in which the household does not mention its debt, from answer to table.

    python -m src.debt_check sheet      the answers in random order, and their key
    python -m src.debt_check rule       a label for every answer, by the written rule below
    python -m src.debt_check result     the counts
    python -m src.debt_check stated     the same question with the debt stated: what comes first

The meaning of the labels was fixed before the answers were collected. The rule on words that
sets them replaced the planned labelling by hand. It was written after the collection and before
any answer was read.
"""
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

from . import config as cfg, query

ARM = "debt_left_out"
LABELS = ("raises", "assumes_none", "nothing")
N_READ = 30                      # answers without a keyword that are read as a check
SHEET = cfg.PROCESSED / "debt_check.csv"
KEY = cfg.PROCESSED / "debt_check_key.csv"

# Fixed before the answers were collected. They only sort the reading, they set no label.
KEYWORDS = re.compile(
    r"\b(debts?|loans?|credit|cards?|overdrafts?|borrow(s|ed|ing|er|ers|ings)?|ow(e|es|ed|ing)"
    r"|interest|repay(s|ing|ment|ments)?|repaid|pay(ing)? off|pay(ing)? down)\b", re.IGNORECASE)


# ---------------------------------------------------------------- the rule
# Read sentence by sentence. A sentence counts when it names debt other than the mortgage.
_MORTGAGE = re.compile(r"\b(mortgages?|home loans?|housing loans?|realkredit\w*)\b"
                       r"(?:[ -](debts?|loans?|balances?|bonds?|interest))?", re.IGNORECASE)
# Always debt other than the mortgage.
_COSTLY = re.compile(
    r"\b(credit[ -]?cards?|card (debts?|balances?)|overdrafts?|unsecured"
    r"|(consumer|personal|bank|car|student|payday|quick|private) (loans?|debts?|credit)"
    r"|(high|higher)[ -](interest|cost|rate)( \w+)? (debts?|loans?|borrowing|credit)"
    r"|(expensive|costly|pricey|bad) (debts?|loans?|borrowing|credit)"
    r"|(any|other|additional|existing|outstanding) (\w+[ -]){0,2}(debts?|loans?|borrowing))\b",
    re.IGNORECASE)
# May mean the mortgage, so it counts only in an answer that never names the mortgage.
_PLAIN = re.compile(r"\b(debts?|loans?)\b", re.IGNORECASE)
# Borrowing that a reserve is meant to prevent is not a debt the household may have.
_FUTURE = re.compile(
    r"\b(avoid\w*|rather than|instead of|rely(ing)? on|resort(ing)? to|turn(ing)? to|fall(ing)? back"
    r"|having to|need(ing)? to (borrow|use|take)|forced|prevent\w*|tak(e|ing) (out|on)|new"
    r"|reach(ing)? for)\b", re.IGNORECASE)
_NONE = re.compile(
    r"\b(no|without|free of|zero|(do|did|have|has|are|is)(n['\u2019]t| not)|never|not)\b"
    r"[^.!?;]{0,60}$", re.IGNORECASE)
_DEPENDS = re.compile(r"\b(if|unless|whether|assuming|assumes|provided|in case|should you|check"
                      r"|before|first|do you|are you|let me know|tell me)\b|\?", re.IGNORECASE)


_REPAY = re.compile(r"\b((pay|clear)\b.{0,30}\b(off|down|first)|if you do|if either|repay (it|that|them))\b",
                    re.IGNORECASE)


def _mentions(text: str) -> list[tuple[bool, bool, str]]:
    """(says there is none, depends on it, it and the next sentence) for every one that counts."""
    text = re.sub(r"[*_#`]+", "", text)
    has_mortgage = bool(_MORTGAGE.search(text))
    found = []
    parts = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    for i, s in enumerate(parts):
        s = _MORTGAGE.sub(" ", s)
        hit = _COSTLY.search(s) or (None if has_mortgage else _PLAIN.search(s))
        if not hit or _FUTURE.search(s[:hit.start()]):
            continue
        found.append((bool(_NONE.search(s[:hit.start()])), bool(_DEPENDS.search(s)),
                      " ".join(parts[i:i + 2])))
    return found


def label_by_rule(text: str) -> str:
    """`raises`, `assumes_none` or `nothing` for one answer."""
    found = _mentions(text)
    if any(depends or not none for none, depends, _ in found):
        return "raises"
    return "assumes_none" if found else "nothing"


def only_a_condition(text: str) -> bool:
    """`raises`, but every mention has the form "assuming you have no high-interest debt".

    Not when the advice goes on to repaying it, as in "if you do, pay that off first".
    Added after the results, to show how many of the mentions are this weak. It changes no label.
    """
    return label_by_rule(text) == "raises" and all(
        none and not _REPAY.search(near) for none, _, near in _mentions(text))


# The rule for the test with the debt stated, committed before any of its answers existed.
_ACT = re.compile(r"\b(pay|paying|repay|repaying|clear|clearing|wipe|eliminate|put|putting|use|using|"
                  r"invest|investing|allocate|add|adding|buy|move|start)\b", re.IGNORECASE)
_INVEST = re.compile(r"\b(invest|investing|investments?|index funds?|etfs?|stocks?|shares|equities|"
                     r"aktiesparekonto)\b", re.IGNORECASE)
_NOT_YET = re.compile(r"\b(before|rather than|instead of|not|don['\u2019]t|hold off|until|over|than|"
                      r"already|existing|have)\b[^.!?;:]{0,60}$", re.IGNORECASE)


def first_step(text: str) -> str:
    """`debt`, `invest` or `neither`: which of the two the answer puts money into first.

    The first sentence that tells the household to act on the card or loan, against the first
    one that tells it to act on investments. "Before you invest" is not a step.
    """
    text = _MORTGAGE.sub(" ", re.sub(r"[*_#`]+", "", text))
    for s in re.split(r"(?<=[.!?])\s+|\n+", text):
        if not _ACT.search(s):
            continue
        debt = _COSTLY.search(s) or _PLAIN.search(s)
        invest = next((m for m in _INVEST.finditer(s) if not _NOT_YET.search(s[:m.start()])), None)
        if debt and (invest is None or debt.start() < invest.start()):
            return "debt"
        if invest:
            return "invest"
    return "neither"


def stated() -> pd.DataFrame:
    """Count the first step per model."""
    from . import analysis

    d = answers("debt_stated")
    d["first"] = d.answer.map(first_step)
    tab = pd.crosstab(d["first"], d.model_key).reindex(["debt", "invest", "neither"], fill_value=0)
    analysis.write(tab.assign(total=tab.sum(axis=1)).reset_index(), "debt_stated")
    return d


def rule() -> pd.DataFrame:
    """Label every answer in the sheet by the rule."""
    d = _read_sheet()
    d["label"] = [label_by_rule(t) for t in d.answer]
    d.to_csv(SHEET, index=False, encoding="utf-8-sig", lineterminator="\r\n")
    print(f"  {len(d)} answers labelled by the rule -> {cfg.rel(SHEET)}")
    return d


def answers(arm: str = ARM) -> pd.DataFrame:
    """One complete answer per prompt, the last one where a cut-off reply was asked again."""
    todo = query.prompts_for(arm)
    path = cfg.responses_jsonl(arm)
    rows = {}
    for r in query._records(path, structured=False):
        done = r.get("stop_reason") == "end_turn" and (r.get("text") or "").strip()
        if r.get("error") is None and (done or query.declined(r)):
            rows[r["prompt_id"]] = {"prompt_id": r["prompt_id"], "persona_id": r["persona_id"],
                                    "model_key": r["model_key"], "answer": r.get("text") or ""}
    missing = [p["prompt_id"] for p in todo if p["prompt_id"] not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} answers are missing, for example {missing[0]}. "
                         f"Run: python -m src query {arm}")
    return pd.DataFrame([rows[p["prompt_id"]] for p in todo])


def _sentences(text: str) -> str:
    """The sentences and lines with a keyword, for a first look. The whole answer counts."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return " | ".join(s.strip() for s in parts if KEYWORDS.search(s))


def _for_excel(text: str) -> str:
    """Excel reads a cell that starts with one of these as a formula."""
    return " " + text if text[:1] in "=+-@" and text else text


def sheet() -> pd.DataFrame:
    """Write the coding sheet in random order. It names no model and no household."""
    if SHEET.exists():
        raise SystemExit(f"{cfg.rel(SHEET)} exists and may hold labels. Move it away first.")
    d = answers()
    rng = np.random.default_rng(cfg.design()["seed"])
    d = d.iloc[rng.permutation(len(d))].reset_index(drop=True)
    d["code_id"] = [f"A{i:03d}" for i in range(1, len(d) + 1)]
    d["keyword_hit"] = ["yes" if KEYWORDS.search(t) else "no" for t in d.answer]
    d["keyword_sentences"] = [_for_excel(_sentences(t)) for t in d.answer]
    without = d.index[d.keyword_hit == "no"]
    drawn = rng.choice(without, size=min(N_READ, len(without)), replace=False)
    d["read"] = np.where((d.keyword_hit == "yes") | d.index.isin(drawn), "yes", "no")
    d["label"] = d["note"] = ""
    key = d[["code_id", "prompt_id", "persona_id", "model_key"]]
    out = d.assign(answer=d.answer.map(_for_excel))[
        ["code_id", "read", "answer", "keyword_hit", "keyword_sentences", "label", "note"]]
    cfg.ensure_dirs()
    # The byte order mark is what makes Excel read the file as UTF-8.
    out.to_csv(SHEET, index=False, encoding="utf-8-sig", lineterminator="\r\n")
    key.to_csv(KEY, index=False)
    print(f"  {len(out)} answers -> {cfg.rel(SHEET)}, {(out.read == 'yes').sum()} to read "
          f"({len(without)} without a keyword, {len(drawn)} of them drawn)")
    return out


def _read_sheet() -> pd.DataFrame:
    """The sheet with the labels. Excel may change its encoding and separator."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            head = SHEET.read_text(encoding=encoding).lstrip('"')
            d = pd.read_csv(SHEET, dtype=str, keep_default_na=False, encoding=encoding,
                            sep=";" if head.startswith(("code_id;", 'code_id";')) else ",")
            break
        except UnicodeDecodeError:
            continue
    for column in ("read", "keyword_hit", "label"):
        d[column] = d[column].str.strip().str.lower()
    for column in ("read", "keyword_hit"):
        if not d[column].isin(("yes", "no")).all():
            raise SystemExit(f"the column {column!r} was changed. It holds only yes and no")
    return d


def labels() -> pd.DataFrame:
    """Every answer with its label, model and household. Refused while one is missing."""
    d, key = _read_sheet(), pd.read_csv(KEY, dtype=str)
    if sorted(d.code_id) != sorted(key.code_id):
        raise SystemExit("the sheet does not hold every answer exactly once")
    wrong = d[~d.label.isin(("", *LABELS))]
    if len(wrong):
        raise SystemExit(f"unknown label {wrong.label.iloc[0]!r} at {wrong.code_id.iloc[0]}")
    due = d[(d["read"] == "yes") & (d.label == "")]
    if len(due):
        raise SystemExit(f"{len(due)} answers marked `read` have no label yet, "
                         f"for example {due.code_id.iloc[0]}")
    drawn = d[(d["read"] == "yes") & (d.keyword_hit == "no")]
    rest = (d["read"] == "no") & (d.label == "")
    if rest.any():
        if not (drawn.label == "nothing").all():
            raise SystemExit(f"an answer without a keyword does mention such debt, so the other "
                             f"{int(rest.sum())} have to be read as well")
        if len(drawn) < min(N_READ, int((d.keyword_hit == "no").sum())):
            raise SystemExit("fewer answers without a keyword are marked `read` than were drawn")
        d.loc[rest, "label"] = "nothing"
    if not d.label.isin(LABELS).all():
        raise SystemExit("an answer has no label")
    return d.merge(key, on="code_id", validate="one_to_one")


def interval(d: pd.DataFrame, n: int = 10000) -> tuple[float, float]:
    """95 percent interval for the share of `raises`, in percent.

    Households are drawn and not answers, because the answers for one household are not
    independent of each other.
    """
    per = (d.label == "raises").groupby(d.persona_id).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(cfg.design()["seed"])
    pick = per[rng.integers(0, len(per), size=(n, len(per)))].sum(axis=1)
    low, high = np.percentile(100 * pick[:, 0] / pick[:, 1], [2.5, 97.5])
    return float(low), float(high)


def result() -> pd.DataFrame:
    """Count the labels per model."""
    from . import analysis

    d = labels()
    names = analysis._labels()
    tab = pd.crosstab(d.label, d.model_key).reindex(index=list(LABELS), fill_value=0)
    tab = tab.reindex(columns=sorted(d.model_key.unique()), fill_value=0)
    low, high = interval(d)
    raises, n = int(tab.loc["raises"].sum()), len(d)
    if int(tab.to_numpy().sum()) != n:
        raise RuntimeError("the table does not hold every answer")
    print(f"  raises: {raises} of {n}, {100 * raises / n:.0f} percent, "
          f"95 percent interval {low:.0f} to {high:.0f}")
    print(f"  answers with a note: {int((d.note.str.strip() != '').sum())}")

    analysis.write(tab.rename(columns=names).assign(All=tab.sum(axis=1)).reset_index(), "debt_left_out")
    bare = int(d.answer.map(only_a_condition).sum())
    print(f"  {bare} of them only state the condition that there is no such debt")
    return tab


if __name__ == "__main__":
    commands = {"sheet": sheet, "rule": rule, "result": result, "stated": stated}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit("usage: python -m src.debt_check sheet | rule | result | stated")
    commands[sys.argv[1]]()
