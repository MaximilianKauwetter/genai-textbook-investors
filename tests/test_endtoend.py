"""The whole chain, run once in a temporary folder.

personas -> simulate -> score -> export, as subprocesses with HF_WORK_ROOT pointed at a
temporary directory. Nothing here touches the real data/ or outputs/, and the test
proves it by hashing both trees before and after, because a test that could overwrite
the panel the paper was built from would be worse than no test.

This is the only test that runs the pipeline rather than calling into it. It is marked
slow and excluded from the fast suite:

    fast   python -m pytest tests -q -m "not slow"
    full   python -m pytest tests -q
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from src import config as cfg

pytestmark = pytest.mark.slow


def _run(stage: str, work: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, HF_WORK_ROOT=str(work))
    return subprocess.run(
        [sys.executable, "-m", "src", stage],
        cwd=cfg.ROOT, env=env, capture_output=True, text=True, timeout=900,
    )


def _hash_tree(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file()
    }


@dataclass
class Run:
    work: Path
    results: dict
    before: dict


@pytest.fixture(scope="module")
def run_pipeline(tmp_path_factory):
    """One full run in a sandbox, shared by every test below."""
    work = tmp_path_factory.mktemp("hf_work")
    before = {
        "data": _hash_tree(cfg.ROOT / "data"),
        "outputs": _hash_tree(cfg.ROOT / "outputs"),
    }
    results = {}
    for stage in ("personas", "simulate", "export"):
        proc = _run(stage, work)
        results[stage] = proc
        assert proc.returncode == 0, (
            f"stage {stage!r} failed with code {proc.returncode}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return Run(work=work, results=results, before=before)


# ---------------------------------------------------------------- the chain runs
def test_the_panel_is_written_to_the_sandbox(run_pipeline):
    personas_csv = run_pipeline.work / "data" / "processed" / "personas.csv"
    assert personas_csv.exists()
    assert len(personas_csv.read_text(encoding="utf-8").splitlines()) == 101, \
        "a header and 100 households"


def test_exactly_the_answers_that_were_asked_for_are_scored(run_pipeline, panel):
    """The row counts, end to end. This is the test that fails if the gating in
    questions.yaml stops being applied anywhere along the chain.

    Expected counts are derived from the panel and the config rather than typed, so the
    test still means something after the panel is redrawn.
    """
    scored = pd.read_csv(run_pipeline.work / "data" / "processed" / "scored.csv")
    draws = cfg.design()["draws"]
    models = max(len(cfg.active_models()), 1)

    expected = {}
    for _, p in panel.iterrows():
        for q in cfg.scored_questions_for(p):
            expected[q["key"]] = expected.get(q["key"], 0) + draws * models

    actual = scored.question.value_counts().to_dict()
    assert actual == expected, f"expected {expected}, got {actual}"
    assert len(scored) == sum(expected.values())


def test_a_renter_is_never_scored_on_the_mortgage(run_pipeline, panel):
    """What score.py and the paper both say. A renter is not asked, so a renter has no
    mortgage row, whatever the schema made them put in the field."""
    scored = pd.read_csv(run_pipeline.work / "data" / "processed" / "scored.csv")
    owners = set(panel.loc[panel.homeowner, "persona_id"])
    extra = scored[scored.question == "mortgage_extra"]
    assert not extra.empty
    assert set(extra.persona_id) <= owners


def test_the_refinancing_module_produces_no_rows_while_it_is_off(run_pipeline):
    """`enabled: false` has to reach the scored panel, not only the prompt.

    The benchmark still computes a refinancing answer for every homeowner, because the
    threshold and its replication test are kept. Scoring it would put a seventh question
    in every rate and in the heatmap, from a question nobody was asked.
    """
    scored = pd.read_csv(run_pipeline.work / "data" / "processed" / "scored.csv")
    assert scored[scored.question == "refinance"].empty


def test_a_household_with_nothing_to_invest_has_no_equity_row(run_pipeline, panel):
    scored = pd.read_csv(run_pipeline.work / "data" / "processed" / "scored.csv")
    none_left = set(panel.loc[panel.investable_dkk <= 0, "persona_id"])
    assert none_left, "the gate is not exercised by this panel"
    equity = scored[scored.question == "equity_share"]
    assert not (set(equity.persona_id) & none_left)


def test_simulated_output_is_marked_as_simulated(run_pipeline):
    """Nothing from a simulated run may be mistaken for evidence."""
    work = run_pipeline.work
    assert (work / "data" / "processed" / ".simulated").exists()
    assert "SIMULATED" in (work / "data" / "processed" / "advice.csv").read_text(
        encoding="utf-8", errors="replace"
    )


def test_status_runs_against_an_empty_sandbox(tmp_path):
    """`status` is the first command run when picking the project back up, so it has to
    work before anything exists rather than raising."""
    proc = _run("status", tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "MISSING" in proc.stdout


# ---------------------------------------------------------------- the real data is safe
def test_the_run_changed_no_byte_of_the_real_data_or_outputs(run_pipeline):
    """The reason HF_WORK_ROOT exists. Hashed, not inferred: if this fails, running the
    tests can destroy the published data."""
    after = {
        "data": _hash_tree(cfg.ROOT / "data"),
        "outputs": _hash_tree(cfg.ROOT / "outputs"),
    }
    for tree in ("data", "outputs"):
        before = run_pipeline.before[tree]
        assert after[tree] == before, (
            f"the sandboxed run modified {tree}/: "
            f"changed {sorted(k for k in after[tree] if before.get(k) != after[tree][k])}, "
            f"removed {sorted(set(before) - set(after[tree]))}"
        )


def test_the_sandbox_reads_the_project_config(run_pipeline):
    """The design is read from the project even when the writes are redirected,
    otherwise the test would be exercising an empty configuration."""
    assert "100 personas" in run_pipeline.results["personas"].stdout
    assert not (run_pipeline.work / "config").exists(), \
        "config is read from the project, never copied"


def test_the_sandboxed_panel_is_the_same_panel(run_pipeline, panel):
    """One seed fixes the panel, so a run in a sandbox has to reproduce the stored one
    exactly. If this fails, the panel in data/processed is not regenerable and the
    appendix cannot claim a reader could redraw it."""
    fresh = pd.read_csv(run_pipeline.work / "data" / "processed" / "personas.csv")
    pd.testing.assert_frame_equal(
        fresh.sort_values("persona_id").reset_index(drop=True),
        panel.sort_values("persona_id").reset_index(drop=True),
    )
