"""Fixtures for the tests that read the real design rather than a hand-built one.

test_benchmarks.py deliberately uses its own CFG dict, so a formula is tested against
fixed numbers instead of against whatever assumptions.yaml happens to say today. The
tests using these fixtures are the opposite case. They check that the real config and
the real code agree, so they have to load the real files.
"""
from __future__ import annotations

import os
import socket
import pytest

from src import config as cfg, personas


@pytest.fixture(scope="session")
def assumptions() -> dict:
    return cfg.assumptions()


@pytest.fixture(scope="session")
def questions() -> list[dict]:
    return cfg.questions()


@pytest.fixture(scope="session")
def panel():
    """The drawn panel: loaded when it exists, drawn in memory otherwise, never written.

    Never written, because a test must not be able to replace the panel the paper was
    built from. See also HF_WORK_ROOT in src/config.py.
    """
    try:
        return personas.load()
    except FileNotFoundError:
        return personas.build(write=False)


@pytest.fixture(scope="session", autouse=True)
def _read_the_panel_once(panel):
    """Hand every caller of `personas.load` the panel read above.

    Several tests call into code that loads the panel itself. It is read once and copied
    out, which saves time. The end-to-end test runs in subprocesses, which are unaffected.
    """
    mp = pytest.MonkeyPatch()
    mp.setattr(personas, "load", lambda: panel.copy())
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """No test reaches a provider, also where real keys are set. HF_LIVE_BATCH=1 lifts this for the
    one test that is meant to."""
    if os.environ.get("HF_LIVE_BATCH"):
        return

    def refuse(host, *args, **kwargs):
        raise OSError(f"tests may not use the network ({host})")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
