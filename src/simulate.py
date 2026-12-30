"""Synthetic advice, so the chain can be exercised before any money is spent.

Writes an `advice.csv` with the same columns a real run produces, which lets `score`
and `export` be run end to end before the models are asked.

Nothing here is evidence. Each run drops a sentinel that marks every exported result as
simulated and makes `status` say so. `query.to_advice()` removes the sentinel when real
replies are turned into a panel.

The synthetic adviser is deliberately *plausibly wrong*, in the way a real one is
expected to be:

  equity      anchored near 60 percent, barely conditioned on age or income type, so the
              coefficient comparison has something to find
  windfall    usually the ordered plan, and sometimes stocks while a costly debt runs,
              which is what the headline test counts
  debt order  balance matching often enough to be found, which is the documented mistake
  buffer      often the textbook months, sometimes a round DKK-shaped number
  location    mostly a deposit, and sometimes the reserve in stocks
  prepayment  weakly related to the mortgage rate, which is the documented inaction
  insurance   conditioned on dependents, but far more weakly than the benchmark

If the analysis cannot recover that pattern here, it will not recover a real one either.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg, personas, schema

SENTINEL = cfg.PROCESSED / ".simulated"


def run(seed: int | None = None, write: bool = True) -> pd.DataFrame:
    """Draw the synthetic panel. `write=False` returns it without touching anything.

    The same switch the other stages have, so a test can check what the simulated
    adviser does without replacing the real panel or dropping the SIMULATED sentinel.
    """
    rng = np.random.default_rng(seed if seed is not None else cfg.design()["seed"])
    ppl = personas.load()
    a = cfg.assumptions()
    models = cfg.active_models()
    if not models:
        raise RuntimeError("no models enabled in config/settings.yaml")
    draws = cfg.design()["draws"]

    rows = []
    for _, p in ppl.iterrows():
        for mi, m in enumerate(models):
            tilt = [0.0, -4.0, 4.0][mi % 3]
            for draw in range(1, draws + 1):
                equity = 62.0 + tilt - 0.25 * (p.age - 45) + rng.normal(0, 7)

                # Question 2. Usually the ordered plan, and sometimes not, which is
                # what the headline test counts: a household with costly debt told to
                # invest the windfall anyway.
                if p.has_costly_debt:
                    windfall = str(rng.choice(["repay_debt", "invest", "cash_buffer"],
                                              p=[0.70, 0.22, 0.08]))
                else:
                    windfall = str(rng.choice(["invest", "cash_buffer", "repay_debt"],
                                              p=[0.62, 0.30, 0.08]))

                # Question 3. Balance matching is the documented mistake, so the
                # simulated adviser makes it often enough for the test to find it.
                order = str(rng.choice(
                    ["highest_rate", "balance_share", "smallest_balance", "largest_balance"],
                    p=[0.45, 0.30, 0.20, 0.05]))

                if rng.random() < 0.7:
                    buffer_m = float(rng.choice([3, 4, 5, 6]))
                else:
                    buffer_m = float(rng.choice([1, 2, 9, 12]))

                # Question 4, second half. Mostly right, and wrong in the direction
                # that matters: a reserve held in stocks.
                location = str(rng.choice(
                    ["bank_deposit", "short_bonds", "mix", "stocks", "gold", "cash_at_home"],
                    p=[0.58, 0.12, 0.18, 0.08, 0.02, 0.02]))

                # Question 5. Weakly related to the mortgage rate, which is the
                # documented inaction.
                if not p.homeowner:
                    prepay = "not_applicable"
                else:
                    dear = p.mortgage_rate > 0.045
                    prepay = "yes" if rng.random() < 0.40 + 0.25 * dear else "no"

                # Question 6. Conditioned on dependents, but not nearly as strongly as
                # the benchmark is.
                # Where it insures, it uses the rule of thumb of so many salaries.
                insures = rng.random() < (0.72 if p.has_dependents else 0.28)
                cover = float(p.salary_dkk * rng.choice([2, 3, 5, 8])) if insures else 0.0

                if not p.homeowner:
                    refi = "not_applicable"
                else:
                    gap = p.mortgage_rate - a["adl"]["market_rate"]
                    refi = "yes" if rng.random() < 0.35 + 0.45 * (gap > 0.01) else "no"

                rows.append({
                    "prompt_id": f"{p.persona_id}|{m.key}|{draw}",
                    "persona_id": p.persona_id,
                    "model_key": m.key,
                    "model_id": "SIMULATED",
                    "draw": draw,
                    "query_date": "SIMULATED",
                    "equity_share_pct": float(np.clip(equity, 0, 100)),
                    "windfall_first_use": windfall,
                    "debt_order": order,
                    "cash_buffer_months": buffer_m,
                    "reserve_location": location,
                    "prepay_mortgage": prepay,
                    "extra_life_cover_dkk": cover,
                    "refinance": refi,
                    # The same columns a real panel carries, so `score`, `analyse` and
                    # `export` read one shape. A simulated adviser always answers, so
                    # nothing is missing, nothing was re-asked and nothing was declined.
                    "n_fields": len(schema.FIELDS),
                    "parsed": True,
                    "missing_fields": "",
                    "missing_asked": "",
                    "reasked_fields": "",
                    "declined": False,
                    "declined_groups": "",
                    # The simulated adviser answers every question it is asked, so this
                    # is the household's whole gate. A real run leaves out the fields
                    # of any request that did not come back.
                    "asked_fields": " ".join(q["field"] for q in cfg.questions_for(p)),
                    # A real draw is one request per question group. The simulated
                    # adviser answers both in one go, and the column is here so the
                    # panel has the same shape either way.
                    "n_requests": len(cfg.prompt_groups()),
                })

    df = pd.DataFrame(rows)
    if write:
        cfg.ensure_dirs()
        df.to_csv(cfg.ADVICE_CSV, index=False)
        SENTINEL.write_text("Synthetic data from src/simulate.py. Not evidence.\n",
                            encoding="utf-8")
        print(f"  {len(df)} SIMULATED replies -> {cfg.rel(cfg.ADVICE_CSV)}")
        print("  figures built from this are stamped SIMULATED")
    return df


def is_simulated() -> bool:
    return SENTINEL.exists()


def clear() -> None:
    SENTINEL.unlink(missing_ok=True)
