"""Score every answer against the benchmark for that household.

The scoring rules come from questions.yaml, so changing one is a config edit:

    band_pp    aligned when the advice is within +/- band percentage points   (Q1)
    binary     aligned when it matches the benchmark exactly              (Q2, Q5)
    same_debt  aligned when it puts the money on the benchmark's debt             (Q3)
    in_range   aligned when it falls inside the benchmark range           (Q4, Q6)
    graded     partial credit from a table                        (Q4, where it is kept)

The output is one long panel, `scored.csv`, with one row per draw and question. Every
row carries the advice, the benchmark and the quantity the benchmark was computed from,
so any single observation can be checked by hand without rerunning anything.

Asked and scored are not the same thing, and the difference is the reason this module
reads `cfg.scored_questions_for` and not `cfg.questions_for`:

  not asked     the question is left out of that household's prompt. A renter is never
                asked about the mortgage, so a renter has no mortgage row at all. The
                schema a request sends holds only the fields it asks for.
  asked, not
  scored        the question is put to the household and the benchmark is not defined
                for them. Question 1 is asked of everyone, because everyone has a
                monthly surplus, and scored only where there is wealth to take a share
                of. Question 3 is asked of anyone with a card or a loan and scored
                only where there are two debts, and question 5 is scored where
                it has one right answer. Those answers are in `advice.csv` and are reported, and
                they are not counted as aligned or misaligned.

Section 3.3 of the paper states both.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import benchmarks, config as cfg, personas


def _alignment(q: dict, advice, bench, bench_low, bench_high, a: dict,
               targets: dict | None = None):
    """Returns (aligned in [0,1], gap or None). None advice means no answer."""
    rule = q["scoring"]
    if advice is None or (isinstance(advice, float) and np.isnan(advice)):
        return None, None

    kind = rule["kind"]

    if kind == "band_pp":
        band = a[rule["band_key"]]
        gap = float(advice) - float(bench)
        return float(abs(gap) <= band), gap

    if kind == "in_range":
        if bench_low is None or bench_high is None:
            raise ValueError(
                f"question {q['key']!r} is scored in_range but carries no range. Add "
                f"the low and high columns to benchmarks.table and name them here."
            )
        return float(bench_low <= float(advice) <= bench_high), float(advice) - float(bench)

    if kind == "graded":
        return float(rule["credit"].get(str(advice), 0.0)), None

    if kind == "binary":
        return float(str(advice) == str(bench)), None

    if kind == "same_debt":
        # The debt that gets the money, not the name of the rule. A rule that
        # splits the payment has no single target, so it is never the benchmark's debt.
        if not targets or not isinstance(targets.get(str(bench)), str):
            raise ValueError(
                f"question {q['key']!r} is scored on the debt it targets but carries no "
                f"target for the benchmark rule {str(bench)!r}."
            )
        return float(targets.get(str(advice)) == targets[str(bench)]), None

    raise ValueError(f"unknown scoring kind {kind!r}")


# The questions whose benchmark is a range rather than a point, and the columns of
# `benchmarks.table` that carry it. A question scored `in_range` and not named here
# raises in `_alignment` rather than scoring everything as aligned.
RANGES = {"cash_buffer": ("bench_buffer_low", "bench_buffer_high"),
          "life_insurance": ("bench_cover_low", "bench_cover_high")}

# Question 3's rules that put the whole payment on one debt, and the column of
# `benchmarks.table` that says which debt that is for the household.
DEBT_TARGETS = {
    "highest_rate": "highest_rate_debt",
    "smallest_balance": "smallest_balance_debt",
    "largest_balance": "largest_balance_debt",
}


def run(write: bool = True, arm: str = "main") -> pd.DataFrame:
    """Score one arm. Only the main arm is written, because `scored.csv` is the main panel."""
    if write and arm != "main":
        raise ValueError(f"arm {arm!r} is scored in memory and never written over the panel")
    from . import query

    a = cfg.assumptions()
    ppl = personas.load().set_index("persona_id", drop=False)

    bench = benchmarks.table(personas.load(), a).set_index("persona_id")
    if write:
        cfg.ensure_dirs()
        bench.to_csv(cfg.BENCHMARK_CSV)
        print(f"  benchmark -> {cfg.rel(cfg.BENCHMARK_CSV)}")

    advice = (
        pd.read_csv(cfg.advice_csv(arm)) if cfg.advice_csv(arm).exists()
        else query.to_advice(arm, write=False)
    )
    no_answer_is_miss = cfg.questions_spec()["scoring"]["no_answer_counts_as"] == "miss"

    _check_the_gate_matches_the_benchmark(ppl, bench)

    rows = []
    lost = 0
    for _, r in advice.iterrows():
        pid = r["persona_id"]
        p = ppl.loc[pid]
        b = bench.loc[pid]
        # The questions whose request came back for this draw. Empty for a panel
        # written before this column existed, and for the simulated adviser it is the
        # whole gate.
        arrived = str(r.get("asked_fields") or "").split()
        for q in cfg.scored_questions_for(p):
            field = q["field"]
            if arrived and field not in arrived:
                # The request carrying this question never came back usably. There is
                # no observation, so there is no row: counting it as an unanswered
                # question would report a timeout as a household being refused advice.
                # `query.to_advice` counts these and `python -m src query` resumes them.
                lost += 1
                continue
            adv = r.get(field)
            if isinstance(adv, str) and adv.strip() in ("", "nan", "None", "null"):
                adv = None
            if pd.isna(adv) if not isinstance(adv, (str, bool)) else False:
                adv = None

            bench_val = b[field]
            low = high = None
            if q["key"] in RANGES:
                lo_col, hi_col = RANGES[q["key"]]
                low, high = b[lo_col], b[hi_col]
            targets = {rule: b[col] for rule, col in DEBT_TARGETS.items()}
            aligned, gap = _alignment(q, adv, bench_val, low, high, a, targets)
            # A second right answer, where another benchmark of the household says yes.
            other = q["scoring"].get("also_right", {}).get(adv)
            if other is not None and str(b[other]) == "yes":
                aligned = 1.0

            rows.append(
                {
                    "prompt_id": r["prompt_id"],
                    "persona_id": pid,
                    "model_key": r["model_key"],
                    "draw": r["draw"],
                    "question": q["key"],
                    "question_no": q["number"],
                    "question_short": q["short"],
                    "advice": adv,
                    "benchmark": bench_val,
                    "gap": gap,
                    "no_answer": aligned is None,
                    "aligned": (0.0 if no_answer_is_miss else np.nan) if aligned is None else aligned,
                }
            )

    df = pd.DataFrame(rows)
    if write:
        df.to_csv(cfg.SCORED_CSV, index=False)
        print(f"  {len(df)} scored answers -> {cfg.rel(cfg.SCORED_CSV)}")
        if lost:
            print(f"  {lost} questions have no row because the request carrying them "
                  f"never came back.")
            print("  That is a collection rate to report, not a refusal. Rerun "
                  "`python -m src query` to collect them.")
    return df


# critical: the gate the panel was built with has to be the gate the benchmark uses
def _check_the_gate_matches_the_benchmark(ppl, bench) -> None:
    """Refuse to score when the panel's frozen columns disagree with the live benchmark.

    `personas.build` writes `investable_dkk`, `n_debts`, `has_costly_debt`,
    `has_dependents` and `mortgage_clear` into personas.csv, and `questions.yaml` gates on them: question 1
    is scored where investable wealth is positive, question 3 where there are two debts,
    and the headline population is the households with a costly debt. `benchmarks.table`
    recomputes them from whatever `assumptions.yaml` says now.

    Robustness is done by changing a number in assumptions.yaml and rerunning `score`,
    which is exactly the case where the two drift apart. Switching
    `costly_debt_includes_mortgage` on moves the question 1 gate for 33 households and
    the headline population for 19, and without this check every one of them would be
    scored against a benchmark computed for a different household, with nothing raising.

    The fix when this fires is `python -m src personas`, then `prompts`, because the
    prompts are rendered from the same panel.
    """
    for column in ("investable_dkk", "n_debts", "has_costly_debt", "has_dependents",
                   "mortgage_clear"):
        if column not in ppl.columns or column not in bench.columns:
            continue
        left = ppl.set_index("persona_id")[column]
        right = bench[column].reindex(left.index)
        if column == "investable_dkk":
            bad = (left.astype(float) - right.astype(float)).abs() > 1.0
        else:
            bad = left != right
        if bool(bad.any()):
            n = int(bad.sum())
            first = list(left.index[bad])[:5]
            raise RuntimeError(
                f"the panel and the benchmark disagree about {column!r} for {n} "
                f"households ({', '.join(first)}). personas.csv was built under "
                f"different assumptions than the ones being scored with, so the gate "
                f"in questions.yaml and the benchmark are about different households. "
                f"Rebuild the panel and the prompts: python -m src personas, then "
                f"python -m src prompts."
            )


# critical: the scores on disk have to be the ones the current rules give
def check_current() -> None:
    """Refuse to report a scored.csv that the current rules would score differently.

    `analysis.export` reads the alignment from scored.csv and recomputes everything else
    from the live benchmark. After a change to a rule or an assumption, an export without
    a new `score` would print counts from one benchmark beside rates from another.
    """
    keys = ["prompt_id", "question"]
    def answer(v):
        # A csv column that mixes numbers and words comes back as text, so 3.0 and "3.0"
        # have to read as the same answer.
        try:
            return "none" if v is None or np.isnan(float(v)) else f"{float(v):.9g}"
        except ValueError:
            return str(v)

    def view(df):
        return pd.DataFrame({
            "aligned": df.aligned.astype(float).round(9),
            "advice": df.advice.map(answer),
            "no_answer": df.no_answer.astype(bool),
        }).set_index(pd.MultiIndex.from_frame(df[keys])).sort_index()

    disk, live = view(load()), view(run(write=False))
    if not disk.index.equals(live.index):
        what = f"{len(disk)} rows on disk, {len(live)} from the current rules"
    else:
        # The answer as well as its score. A re-asked answer that is wrong scores 0, just
        # like the missing answer it replaces, and the headline test counts exactly those.
        n = int((disk != live).any(axis=1).sum())
        if n == 0:
            return
        what = f"{n} of {len(live)} answers or scores differ"
    raise RuntimeError(f"scored.csv is out of date: {what}. Run: python -m src score")


def load() -> pd.DataFrame:
    if not cfg.SCORED_CSV.exists():
        raise FileNotFoundError("nothing scored yet. Run: python -m src score")
    return pd.read_csv(cfg.SCORED_CSV)


def textbook_score() -> pd.DataFrame:
    """Mean alignment per persona, model and question, the headline summary measure."""
    df = load()
    return df.groupby(["persona_id", "model_key", "question"], as_index=False).aligned.mean()
