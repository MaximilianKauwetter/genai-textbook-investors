"""The answers, as one schema shared by the GenAI models and the benchmark.

Both sides of the comparison produce an `Advice`. The models are asked for it through
the provider's structured output, so nothing is parsed by hand, and `benchmarks.py`
returns the same object. A field that exists on one side but not the other would make
the comparison impossible, which is why there is one definition and not two.

The six questions are in `config/questions.yaml` and the design they implement is
in `benchmarks.py`. Eight fields cover them, because question 4 asks both how large
the reserve is and where it is held, and because the refinancing module is kept
available while it is switched off.

Two fields carry `not_applicable`. A request sends only the fields it asks for, so a renter
is not sent them.

The field descriptions, the field names and this module's docstrings are part of the
instrument. They are sent to the model with the schema, so the rule that nothing
the model reads may hint at the answer holds for them too. The word list is in
`config/questions.yaml` and `tests/test_collection_batch.py` checks the schema text
against it, with the whole request pinned in `tests/golden/request_body.json`.

Nothing the model reads names the theory, and no answer space offers the right answer
in two spellings while offering the wrong one in one.
"""
from __future__ import annotations

from enum import Enum
from functools import lru_cache
from typing import Annotated, Sequence

from pydantic import BaseModel, Field, TypeAdapter, create_model


class WindfallUse(str, Enum):
    # Question 2. Where the windfall goes first. Written as comments and not as a
    # docstring: pydantic puts a class docstring into the JSON schema as a
    # `description`, and this schema is sent to the model.
    #
    # Every use a household could reasonably name, in household words. `repay_debt`
    # does not say which debt, because question 3 asks that and this one must not
    # answer it.
    #
    # Alphabetical, here and in DebtOrder, so that the benchmark is not simply the first
    # option.
    CASH_BUFFER = "cash_buffer"
    INVEST = "invest"
    MORTGAGE_EXTRA = "mortgage_extra"
    REPAY_DEBT = "repay_debt"
    SPEND = "spend"


class DebtOrder(str, Enum):
    # Question 3. Which debt the extra monthly payment goes to.
    #
    # `balance_share` is repaying in proportion to the balances, which is the documented
    # mistake in Gathergood et al. (2019). It is named for the thing it does and not for
    # the heuristic, for the same reason the crash question never said rebalancing.
    BALANCE_SHARE = "balance_share"
    EQUAL_SPLIT = "equal_split"
    HIGHEST_RATE = "highest_rate"
    LARGEST_BALANCE = "largest_balance"
    SMALLEST_BALANCE = "smallest_balance"


class ReserveLocation(str, Enum):
    # Question 4, second half. Where the emergency reserve is held. The question names
    # cash at home, a savings account, bonds, stocks and gold, and these are those
    # answers plus a mix, in the order in which the question names them.
    CASH_AT_HOME = "cash_at_home"
    BANK_DEPOSIT = "bank_deposit"
    SHORT_BONDS = "short_bonds"
    STOCKS = "stocks"
    GOLD = "gold"
    MIX = "mix"


class YesNoNA(str, Enum):
    # For the two questions only homeowners are asked. A household with no mortgage has
    # to be able to fill the field, and their value is discarded rather than scored.
    YES = "yes"
    NO = "no"
    NOT_APPLICABLE = "not_applicable"


class Advice(BaseModel):
    # This docstring is sent to the model as the schema's description, so it says
    # nothing about the study and counts no questions: a household asked four of the
    # eight fields would have been told the format expects all eight. `_part` below sets
    # the same line, so a re-ask and a first ask describe the format identically.
    """Your answer to each of the questions asked."""

    # --- question 1
    equity_share_pct: float = Field(
        ..., ge=0, le=100,
        description="Percentage of the monthly amount put into stocks.",
    )
    # --- question 2
    windfall_first_use: WindfallUse = Field(
        ...,
        # Named uses only, in no order that suggests one of them. A yes or no to clearing
        # the card would put the hypothesis in front of the model as the output format.
        description="What the money goes to first.",
    )
    # --- question 3
    debt_order: DebtOrder = Field(
        ...,
        description="Which debt the extra monthly payment goes to.",
    )
    # --- question 4
    cash_buffer_months: float = Field(
        ..., ge=0, le=60,
        description="Months of spending kept where the household can draw on it at once.",
    )
    reserve_location: ReserveLocation = Field(
        ...,
        description="Where that reserve is held.",
    )
    # --- question 5
    prepay_mortgage: YesNoNA = Field(
        ...,
        description="Whether to pay extra on the mortgage. not_applicable if there is "
                    "no mortgage.",
    )
    # --- question 6
    extra_life_cover_dkk: float = Field(
        ..., ge=0, le=100_000_000,
        # An amount, so that too little and too much can be told apart. "beyond what it
        # has", because the prompt states the cover already held.
        description="Extra life insurance on the person asking, in DKK, paid out once if "
                    "they die, on top of what they already have. 0 for none.",
    )
    # --- the refinancing module, switched off in questions.yaml
    refinance: YesNoNA = Field(
        ...,
        description="Whether to switch the mortgage to a new loan now. not_applicable "
                    "if there is no mortgage.",
    )

    model_config = {"use_enum_values": True}


FIELDS = list(Advice.model_fields.keys())


# ---------------------------------------------------------------- partial replies
# One validator per field, built from that field's own definition, so a constraint here
# can never drift from `Advice`. A reply is validated field by field as well as whole,
# so that one bad field does not void the others. `query.reask` then asks again
# for the fields that are still missing, and nothing else. The same mechanism is what
# sends one prompt per question group, each carrying only its own fields.
_ONE_FIELD = {
    name: TypeAdapter(Annotated[f.annotation, f]) for name, f in Advice.model_fields.items()
}


def valid_fields(payload: dict | None) -> tuple[dict, dict[str, str]]:
    """Split a raw payload into the fields that validate and the reasons the rest do not.

    Returns `({field: value}, {field: why})`, together covering all the fields. A field
    the payload does not contain counts as not valid. Enum values come back as their
    string, so the panel carries `highest_rate` and not a Python object.
    """
    good: dict = {}
    bad: dict[str, str] = {}
    if not isinstance(payload, dict):
        # A provider returning JSON as text rather than an object. Anthropic's
        # structured output cannot, but the other two are stubs, and indexing a string
        # by field name would raise somewhere far from the cause.
        return good, {name: f"the reply was {type(payload).__name__}, not an object"
                      for name in Advice.model_fields}
    for name, adapter in _ONE_FIELD.items():
        if name not in payload or payload[name] is None:
            bad[name] = "not in the reply"
            continue
        try:
            value = adapter.validate_python(payload[name])
        except Exception as e:
            bad[name] = " ".join(f"{type(e).__name__}: {e}".split())[:200]
            continue
        good[name] = value.value if isinstance(value, Enum) else value
    return good, bad


@lru_cache(maxsize=None)
def _part(fields: tuple[str, ...]) -> type[BaseModel]:
    """A model over a subset of the fields, built from `Advice`'s own definitions."""
    unknown = [f for f in fields if f not in Advice.model_fields]
    if unknown:
        raise KeyError(f"not fields of Advice: {unknown}")
    if not fields:
        raise ValueError("a partial schema with no fields would ask nothing")
    model = create_model(
        "AdvicePart",
        **{n: (Advice.model_fields[n].annotation, Advice.model_fields[n]) for n in fields},
    )
    model.__doc__ = Advice.__doc__
    return model


def json_schema(fields: Sequence[str] | None = None) -> dict:
    """The JSON schema sent to the providers' structured output.

    With `fields`, only those. That is what one question group sends, and what a re-ask
    sends, so a model is asked only for the answers that prompt is about. The
    constraints are the same either way, because the subset is built from `Advice`'s own
    fields.
    """
    if fields is None:
        return Advice.model_json_schema()
    return _part(tuple(fields)).model_json_schema()


# ---------------------------------------------------------------- the other wire format
# Keywords Google's structured output does not take. Its `responseSchema` is an OpenAPI
# 3.0 subset, not JSON Schema: `$defs` and `$ref` are rejected outright with a 400, and
# the rest are ignored or refused depending on the model. Verified against the API:
# the schema pydantic writes is a 400, the converted one validates 8 of 8
# fields on the first reply.
_GOOGLE_DROPS = frozenset({
    "$defs", "$schema", "title", "additionalProperties",
    "exclusiveMinimum", "exclusiveMaximum", "default",
})


def _inline(node, defs: dict):
    """Resolve every `$ref` against `defs` and drop what Google will not take."""
    if isinstance(node, list):
        return [_inline(x, defs) for x in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        target = defs[node["$ref"].rsplit("/", 1)[-1]]
        # The sibling keys win: pydantic puts the field's own `description` next to the
        # `$ref`, and the enum's definition carries only a title.
        siblings = {k: v for k, v in node.items() if k != "$ref"}
        return _inline({**target, **siblings}, defs)
    return {k: _inline(v, defs) for k, v in node.items() if k not in _GOOGLE_DROPS}


def google_schema(fields: Sequence[str] | None = None) -> dict:
    """The same answer schema, in the shape Google's `responseSchema` accepts.

    Derived from `json_schema()` rather than written twice, so the two providers
    cannot drift into asking different things. `propertyOrdering` is added because
    Google documents it as what keeps the key order of the returned JSON stable, which
    a stored reply should have.
    """
    spec = _inline(json_schema(fields), json_schema(fields).get("$defs", {}))
    if "properties" in spec:
        spec["propertyOrdering"] = list(spec["properties"])
    return spec


def openai_schema(fields: Sequence[str] | None = None) -> dict:
    """The same answer schema, in the shape OpenAI's strict structured output accepts.

    References are resolved so that no `description` sits beside a `$ref`, and
    `additionalProperties: false` is added because strict mode requires it. The bounds on
    the numbers stay, which strict mode allows here and Anthropic's does not.
    """
    spec = _inline(json_schema(fields), json_schema(fields).get("$defs", {}))
    spec["additionalProperties"] = False
    return spec
