"""Paths and settings: the one place that knows where things live.

Everything configurable is in `config/*.yaml`. This module reads those files, resolves
paths against the project root and hands the rest of `src/` plain Python objects, so no
other module opens a YAML file or builds a path.

    config/   what the experiment IS      edited often, printed in the appendix
    src/      how it is RUN               edited rarely, nobody reads it in the paper
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"        # always read from the project, never from WORK
PROMPT_DIR = CONFIG_DIR / "prompts"

# Everything a run WRITES lives under WORK, which is the project itself unless
# HF_WORK_ROOT says otherwise. The end-to-end test points it at a temporary folder, so a
# test run cannot overwrite the real data/ or outputs/. The design in config/ is read
# from ROOT either way, because the design is the thing under test.
WORK = Path(os.environ.get("HF_WORK_ROOT") or ROOT).resolve()

DATA = WORK / "data"
RAW = DATA / "raw"                  # JSONL requests and responses. Append-only.
PROCESSED = DATA / "processed"      # derived panels, reproducible from raw

OUTPUTS = WORK / "outputs"          # the results as CSV files

PERSONAS_CSV = PROCESSED / "personas.csv"
PROMPTS_JSONL = PROCESSED / "prompts.jsonl"
BENCHMARK_CSV = PROCESSED / "benchmark.csv"
ADVICE_CSV = PROCESSED / "advice.csv"       # one row per reply, in schema fields
SCORED_CSV = PROCESSED / "scored.csv"       # long: reply x question, with alignment


def responses_jsonl(arm: str = "main") -> Path:
    """One file per arm, so the main run is never mixed with a robustness variant."""
    return RAW / f"responses_{arm}.jsonl"


def batches_jsonl(arm: str = "main") -> Path:
    """Every batch submitted, with the ids it carries. Append-only.

    A Message Batch is asynchronous and may take up to 24 hours, so the batch id has to
    outlive the process that created it. Without this file a crash while waiting would
    mean paying for the same 1,500 replies twice, since nothing in data/raw would yet
    record that they are already bought and waiting on the provider's side.
    """
    return RAW / f"batches_{arm}.jsonl"


def advice_csv(arm: str = "main") -> Path:
    """The advice panel of one arm. Only the main arm writes the one the paper scores."""
    return ADVICE_CSV if arm == "main" else PROCESSED / f"advice_{arm}.csv"


def ensure_dirs() -> None:
    for d in (RAW, PROCESSED, OUTPUTS):
        d.mkdir(parents=True, exist_ok=True)


def rel(path: Path) -> Path:
    """A path shortened for printing, relative to WORK.

    Falls back to the absolute path rather than raising, for the paths that live under
    ROOT instead of WORK. `status` is what says whether WORK has been redirected, since
    these lines look identical either way.
    """
    try:
        return path.relative_to(WORK)
    except ValueError:
        return path


# ---------------------------------------------------------------- yaml
def _load(name: str) -> dict:
    path = CONFIG_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"missing config file: {path}")
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=None)
def settings() -> dict:
    return _load("settings.yaml")


@lru_cache(maxsize=None)
def assumptions() -> dict:
    """The numbers the benchmark rests on. Fixed before any query, reported in the paper."""
    return _load("assumptions.yaml")


@lru_cache(maxsize=None)
def personas_spec() -> dict:
    return _load("personas.yaml")


@lru_cache(maxsize=None)
def questions_spec() -> dict:
    return _load("questions.yaml")


@lru_cache(maxsize=None)
def prompt(name: str) -> str:
    """A prompt template, read once per process like the YAML above it.

    Cached because `personas.render` is called for every household and read the file
    each time. The design does not change during a run, and an edit to a template is
    picked up by the next one.
    """
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")


def unverified() -> list[str]:
    """Every assumption still marked `TODO verify`, found by reading the raw YAML text.

    `status` prints these. A number still on this list must not appear in the paper as
    fact.
    """
    out = []
    for name in ("assumptions.yaml", "personas.yaml"):
        for i, line in enumerate((CONFIG_DIR / name).read_text(encoding="utf-8").splitlines(), 1):
            # A backticked `TODO verify` is the rule being stated, not a value carrying
            # the marker, so it is not counted.
            if "TODO verify" in line and "`TODO verify`" not in line:
                out.append(f"{name}:{i} {line.strip().lstrip('#').strip()}")
    return out


# ---------------------------------------------------------------- typed views
@dataclass(frozen=True)
class Model:
    key: str
    label: str
    provider: str
    id: str


def active_models() -> list[Model]:
    return [
        Model(m["key"], m["label"], m["provider"], m["id"])
        for m in settings()["models"]
        if m.get("enabled", False)
    ]


def arm_models(arm: str = "main") -> list[Model]:
    """The models one arm asks. An arm without its own list asks the main three."""
    own = settings()["arms"][arm].get("models")
    if not own:
        return active_models()
    return [Model(m["key"], m["label"], m["provider"], m["id"]) for m in own]


def questions(include_disabled: bool = False) -> list[dict]:
    """The questions the design asks, in order.

    An item with `enabled: false` is a module that is switched off: the refinancing
    question is kept in the file with its benchmark and its tests while it is not part
    of the main arm. Nothing reaches a prompt or a scored row unless it is enabled, so
    switching it on is a one-line config edit.
    """
    qs = questions_spec()["questions"]
    if include_disabled:
        return qs
    return [q for q in qs if q.get("enabled", True)]


def prompt_groups() -> list[str]:
    """The question groups, in the order their requests go out.

    Each group is a separate request for the same household, so a question cannot be
    primed by one answered before it. Question 2 is a group of its own and goes first,
    because nothing may have mentioned debt before the household asks what to do with
    a windfall.
    """
    groups = questions_spec().get("prompt_groups") or ["main"]
    used = {q.get("prompt_group", "main") for q in questions(include_disabled=True)}
    unknown = used - set(groups)
    if unknown:
        raise ValueError(
            f"questions.yaml has prompt_group {sorted(unknown)} which is not in "
            f"prompt_groups {groups}"
        )
    return list(groups)


def windfall_sources() -> list[str]:
    return list(questions_spec()["windfall_sources"])


def say_amount(v: float) -> float:
    """An amount the way a person says it: two significant digits, and steps of 50,000 from
    one million on."""
    v = float(v)
    if v <= 0:
        return 0.0
    step = 50_000.0 if v >= 1_000_000 else 10.0 ** max(len(str(int(v))) - 2, 0)
    return float(int(v / step + 0.5) * step)      # halves up, not to the even step


def amounts_for(persona) -> dict[str, float]:
    """The DKK amounts the question text names, for one household.

    Shares of that household's own income rather than one figure for everyone, so the
    question is proportionate to the balance sheet it is asked about. Rounded so the
    prompt reads like something a person would say.
    """
    p = persona if isinstance(persona, dict) else persona.to_dict()
    salary = float(p["salary_dkk"])
    base = {"monthly_salary": salary / 12.0, "yearly_salary": salary}
    out = {}
    for name, spec in questions_spec()["amounts"].items():
        if spec["of"] not in base:
            raise ValueError(f"amount {name!r} is of {spec['of']!r}, which is not a known base")
        raw = base[spec["of"]] * float(spec["share"])
        step = float(spec.get("round_to") or 1)
        # From 100,000 on in the words a person uses, 100,000 and not 104,000.
        out[name] = say_amount(max(round(raw / step) * step, step))
    return out


def applies(q: dict, persona) -> bool:
    """Whether a question applies to a persona, per its `applies_when:` expression.

    Evaluated against the persona's own attributes with no builtins in scope. The
    expression comes from the config file. A model reply never reaches here.
    """
    expr = q.get("applies_when")
    if not expr:
        return True
    scope = persona if isinstance(persona, dict) else persona.to_dict()
    try:
        return bool(eval(expr, {"__builtins__": {}}, scope))  # noqa: S307 - see docstring
    except Exception as e:
        raise ValueError(f"applies_when {expr!r} for {q['key']!r} failed: {e}") from e


def _parent(q: dict) -> dict | None:
    """The question whose text also asks this one, if any."""
    key = q.get("asked_within")
    if not key:
        return None
    for other in questions(include_disabled=True):
        if other["key"] == key:
            return other
    raise ValueError(f"{q['key']!r} is asked within {key!r}, which is not a question")


def _is_asked(q: dict, persona) -> bool:
    """Whether the household is asked this question at all.

    An item answered inside another item's question inherits that question's condition
    unless it states its own, because a household that is not asked where to keep a
    reserve has not been asked about the reserve at all.
    """
    parent = _parent(q)
    if parent is not None and "applies_when" not in q:
        return _is_asked(parent, persona)
    return applies(q, persona)


def questions_for(persona) -> list[dict]:
    """Every question put to this household, including the ones without their own text."""
    return [q for q in questions() if _is_asked(q, persona)]


def asked_questions_for(persona) -> list[dict]:
    """The questions that get their own numbered line in this household's prompt."""
    return [q for q in questions_for(persona) if q.get("ask")]


def scored_questions_for(persona) -> list[dict]:
    """The questions whose answer is compared with a benchmark for this household.

    Asked and scored are not the same. A household can be asked a question whose
    benchmark is not defined for them, and then the answer is recorded and reported but
    not counted as aligned or misaligned. Question 1 is asked of everyone and scored
    only where there is wealth to take a share of, and question 3 is asked of anyone
    with a card or a loan and scored only where there are two debts.
    """
    out = []
    for q in questions_for(persona):
        expr = q.get("scored_when")
        if expr and not applies({"applies_when": expr, "key": q["key"]}, persona):
            continue
        out.append(q)
    return out


def fields_for_group(persona, group: str) -> list[str]:
    """The schema fields one request asks this household for."""
    return [q["field"] for q in questions_for(persona)
            if q.get("prompt_group", "main") == group]


def design() -> dict:
    return settings()["design"]


# ---------------------------------------------------------------- credentials
# Where a .env may sit, in the order they are read. `setdefault` below means the
# first file to define a name wins and a name already in the environment beats both.
#
# A file in the top folder or in config/ is found. Both are gitignored.
ENV_FILES = (ROOT / ".env", CONFIG_DIR / ".env")

# The environment variables each provider's key may be under, in order. More than one
# because Google's own tools use different names: the official SDK looks for GEMINI_API_KEY
# or GOOGLE_API_KEY, and the README names it GOOGLE_AI_STUDIO_KEY.
KEY_NAMES = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "google": ("GOOGLE_AI_STUDIO_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
}


def load_env() -> None:
    """Read the .env files into the environment, without overriding what is set.

    Never logs, prints or returns a value. A key that reaches a log is a key that has
    to be rotated, and the logs in data/raw are published.
    """
    for env_file in ENV_FILES:
        if not env_file.exists():
            continue
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def key_name(provider: str) -> str | None:
    """Which variable the key was found under, for `status` to report. Not the key."""
    load_env()
    for name in KEY_NAMES.get(provider, (provider.upper() + "_API_KEY",)):
        if os.environ.get(name):
            return name
    return None


def api_key(provider: str) -> str | None:
    """The key for a provider, from the environment or a .env (never committed)."""
    load_env()
    for name in KEY_NAMES.get(provider, (provider.upper() + "_API_KEY",)):
        value = os.environ.get(name)
        if value:
            return value
    return None
