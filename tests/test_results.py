"""The exported results: plain data, and the numbers of the paper."""
import pandas as pd
import pytest

from src import analysis, config as cfg, simulate

pytestmark = pytest.mark.skipif(simulate.is_simulated() or not cfg.SCORED_CSV.exists(),
                                reason="needs the published answers")


def test_the_main_results():
    """Pinned to table 2 of the paper."""
    d = analysis.main_results()
    t = d.pivot(index="question", columns="model", values="value")
    assert t.loc["1 Investing", ["Model A", "Model B", "Model C", "Extra check"]].round(2).tolist() == [
        0.53, 0.63, 0.69, 0.72]
    right = t.drop("1 Investing")[["Model A", "Model B", "Model C", "Extra check", "Constant"]]
    assert right.round(0).astype(int).to_numpy().tolist() == [
        [86, 89, 90, 89, 63], [100, 100, 100, 100, 100], [100, 100, 100, 100, 100],
        [31, 28, 32, 33, 48], [78, 85, 86, 86, 94], [62, 60, 64, 60, 68]]
    assert d.drop_duplicates("question").households.tolist() == [69, 100, 42, 100, 100, 49, 100]


def test_the_robustness_results():
    """Pinned to table 11 of the paper."""
    d = analysis.robustness_results().set_index("change")
    row = d.loc["Private employee, theta = 0.1 instead of 0.2"]
    assert (row.households_moved, *row[["Model A", "Model B", "Model C"]].astype(float).round(2)) == (
        19, 0.23, 0.28, 0.29)


@pytest.mark.slow
def test_export_writes_plain_data_only(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "OUTPUTS", tmp_path)
    analysis.export()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"{n}.csv" for n in analysis.RESULTS)
    for p in tmp_path.iterdir():
        assert len(pd.read_csv(p)) and "\\" not in p.read_text(encoding="utf-8"), p.name
