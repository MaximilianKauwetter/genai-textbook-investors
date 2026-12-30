"""Build the prompts and put them to the models.

Two guarantees the paper depends on:

  append-only   every request and response is written to data/raw/responses_<arm>.jsonl
                and never rewritten. The raw record is the evidence. It carries the
                model id, the timestamp, the persona id, the draw number and the token
                counts, so the run can be described exactly in the paper.
  resumable     a run skips prompt_ids already in the file. An interrupted collection
                costs nothing to restart, and a third model can be added later without
                requerying the first two.

The main arm uses the provider's structured output against `schema.Advice`, so nothing
is parsed by hand. The free-text arm skips the schema and is coded afterwards by a judge
model, which is the point of that robustness check.

Two ways to send the same requests, chosen by `querying.mode` in settings.yaml:

  concurrent    one HTTP request per prompt, eight at a time. Replies in seconds.
  batch         one batch per model, at half the token price on all three providers. It
                is asynchronous: small batches finish in minutes and a provider may
                take 24 hours. The batch id is written to data/raw before the first
                poll, so waiting can be interrupted without paying twice.

Both paths build their request body with the same function, so the cheaper half of a
collection can never drift from the other half.

`reask` is the third entry point. A reply whose fields do not all validate keeps the
ones that do, and the household is asked again for the rest, in the same words, with a
schema holding only the missing fields. See `to_advice`.

Anthropic goes through its SDK. OpenAI and Google go through their REST APIs on the
standard library. All three have a batch path, see `BATCHES`.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone

import pandas as pd

from . import benchmarks, config as cfg, personas, schema
from .schema import google_schema, json_schema, openai_schema


class NoCredentials(RuntimeError):
    pass


class DailyQuotaExhausted(RuntimeError):
    """A per-day quota, which is not something to retry or sleep off.

    Google reports a per-minute and a per-day quota as the same 429 with the same
    message, and they need opposite handling: the per-minute one resets in seconds, the
    per-day one can take many hours. Retrying
    it three times with a backoff would burn the retry budget of every remaining prompt
    and fill data/raw with failures. `_one` lets this one through, the run stops, and
    because `resume` skips what is already collected, tomorrow's run continues where
    this one ended.
    """


# How many times one question may be put to one household. Two: the first ask and one
# re-ask for an answer that did not come back. Asking a model repeatedly until it answers
# would measure how long it holds out rather than what it advises.
MAX_ASKS = 2


# ---------------------------------------------------------------- prompts
def build_prompts(write: bool = True, arm: str = "main") -> list[dict]:
    """Every prompt of one arm. Only the main arm's are stored, in prompts.jsonl."""
    if write and arm != "main":
        raise ValueError("only the main arm's prompts are written to prompts.jsonl")
    df = personas.load()
    models = cfg.arm_models(arm)
    if not models:
        raise RuntimeError("no models enabled in config/settings.yaml")

    arm_cfg = cfg.settings()["arms"][arm]
    draws = arm_cfg.get("draws", cfg.design()["draws"])
    omit = arm_cfg.get("omit", ())
    structured = arm_cfg.get("structured_output", True)
    system = cfg.prompt("system")

    groups = [g for g in cfg.prompt_groups() if g in arm_cfg.get("groups", cfg.prompt_groups())]
    if arm_cfg.get("households") == "costly_debt":
        a = cfg.assumptions()
        df = df[[benchmarks.has_costly_debt(p, a) for _, p in df.iterrows()]]
    elif arm_cfg.get("households") == "no_costly_debt":
        t = benchmarks.table(df, cfg.assumptions())
        df = df[(t.equity_share_defined & ~t.has_costly_debt.astype(bool)).to_numpy()]
    elif arm_cfg.get("households"):
        raise ValueError(f"unknown household filter {arm_cfg['households']!r}")

    if arm_cfg.get("change"):
        df = personas.one_fact_changed(df, arm_cfg["change"])
    only = arm_cfg.get("only")

    out: list[dict] = []
    for _, p in df.iterrows():
        # One prompt per question group, in the order the groups are listed. The groups
        # are separate requests with no shared conversation, which is what keeps one
        # question from being primed by another: question 2 asks what to do with a
        # windfall and must not follow a question that has already mentioned debt.
        rendered = []
        for g in groups:
            keys = [q["key"] for q in cfg.questions_for(p)
                    if q.get("prompt_group", "main") == g and (only is None or q["key"] in only)]
            if not keys:
                continue            # this household is asked nothing in this group
            fields = cfg.fields_for_group(p, g) if only is None else [
                q["field"] for q in cfg.questions_for(p) if q["key"] in keys]
            rendered.append((g, keys, fields if structured else None,
                             personas.render(p, group=g, omit=omit, only=only)))

        for m in models:
            for draw in range(1, draws + 1):
                for g, keys, fields, text in rendered:
                    out.append(
                        {
                            "prompt_id": f"{p.persona_id}|{m.key}|{draw}|{g}",
                            "persona_id": p.persona_id,
                            "model_key": m.key,
                            "model_id": m.id,
                            "provider": m.provider,
                            "draw": draw,
                            "group": g,
                            "asked": keys,
                            # Narrows the structured output to this group's answers, so
                            # a prompt cannot be answered with a field it never asked.
                            "fields": fields,
                            "system": system,
                            "user": text,
                        }
                    )

    if write:
        cfg.ensure_dirs()
        with cfg.PROMPTS_JSONL.open("w", encoding="utf-8") as fh:
            for r in out:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  {len(out)} prompts -> {cfg.rel(cfg.PROMPTS_JSONL)}")
        n_groups = len({r["group"] for r in out})
        print(f"  ({len(df)} personas x {len(models)} models x {draws} draws x up to "
              f"{n_groups} question groups)")
        for g in cfg.prompt_groups():
            n = sum(1 for r in out if r["group"] == g)
            if n:
                print(f"    group {g:<10} {n} requests")
        asked_counts = pd.Series([k for r in out for k in r["asked"]]).value_counts()
        for key, n in asked_counts.items():
            print(f"    {key:<16} {n}")
    return out


def load_prompts() -> list[dict]:
    if not cfg.PROMPTS_JSONL.exists():
        raise FileNotFoundError("no prompts yet. Run: python -m src prompts")
    with cfg.PROMPTS_JSONL.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def prompts_for(arm: str = "main") -> list[dict]:
    """The prompts an arm sends, refused if the stored ones are stale.

    An arm with its own models or its own part of the design is rendered from the current
    design each time, so it has no stored copy that could go stale. Its raw records carry
    the text that was sent.
    """
    if {"models", "draws", "groups", "households", "omit"} & set(cfg.settings()["arms"][arm]):
        return build_prompts(write=False, arm=arm)
    todo = load_prompts()
    assert_prompts_current(todo)
    return todo


def assert_prompts_current(stored: list[dict]) -> None:
    """Refuse to query on prompt text that no longer matches the renderer.

    The prompts are written to data/processed once and queried later, possibly days
    later and after other work. Anything touching `personas.render`, a question's
    wording or the gating leaves that file stale, and querying a stale file means paying
    for replies to a household description that is not the one the benchmark is computed
    from. Nothing downstream could detect it, because the replies parse and the panel
    still joins. Cheap to check, so it is checked every time.
    """
    fresh = {r["prompt_id"]: r for r in build_prompts(write=False)}
    for r in stored:
        f = fresh.get(r["prompt_id"])
        if f is None:
            raise RuntimeError(
                f"stored prompt {r['prompt_id']!r} is not in the current design. "
                f"Rebuild with: python -m src prompts"
            )
        # Every field that decides what is sent, not only the household text. A changed
        # system prompt or a repointed model id would otherwise go unnoticed.
        for field in ("user", "asked", "system", "model_id", "provider"):
            if f.get(field) != r.get(field):
                raise RuntimeError(
                    f"the stored prompts are stale: {r['prompt_id']!r} differs from the "
                    f"current design in {field!r}. Nothing may be queried on them. "
                    f"Rebuild with: python -m src prompts"
                )

    missing = set(fresh) - {r["prompt_id"] for r in stored}
    if missing:
        raise RuntimeError(
            f"the stored prompts are stale: {len(missing)} prompts in the current "
            f"design are not in the file, for example {sorted(missing)[0]!r}. "
            f"Rebuild with: python -m src prompts"
        )


def preview(n: int = 1) -> None:
    """Print the first n prompts. Read these before spending anything."""
    for r in load_prompts()[:n]:
        print("=" * 72)
        print(f"{r['prompt_id']}  ({r['model_id']})")
        print("-" * 72)
        print(r["user"])


# ---------------------------------------------------------------- providers
def _anthropic_body(p: dict, sampling: dict, structured: bool) -> dict:
    """The request body for one prompt, used by both the concurrent and batch paths.

    One builder on purpose. With two, a batch run and a concurrent run could put
    different requests to the model while every test still passed, and half the
    collection would answer a slightly different instrument.

    `p["fields"]`, when set, narrows the structured output to those fields. That is a
    re-ask: the model is asked again only for the answers that did not come back.
    """
    body = {
        "model": p["model_id"],
        "max_tokens": sampling["max_tokens"],
        "system": p["system"],
        "messages": [{"role": "user", "content": p["user"]}],
    }
    if sampling.get("temperature") is not None:
        body["temperature"] = sampling["temperature"]

    if structured:
        # Tool-shaped structured output: the schema is the tool's input, so the reply
        # comes back as a validated object rather than prose to be parsed.
        #
        # `tool_choice` is "auto" and not a forced call. On claude-opus-5-5 and
        # claude-sonnet-5-5 a `tool_choice` of type "tool" or "any" is refused with a
        # 400, on the Batches endpoint too. Measured against both models.
        #
        # Deliberately WITHOUT `strict: true`, although it is the documented companion
        # to auto. Strict refuses `minimum` and `maximum` on a number, so sending it
        # would mean dropping the 0 to 100 bound on the equity share and the 0 to 60
        # bound on the buffer from the schema the model reads. Those bounds are part of
        # the instrument. Worse, strict makes the provider guarantee a valid object,
        # and the share of replies that fail to validate is a number the paper reports:
        # guaranteeing it away would not improve the data, it would delete a result.
        # `schema.valid_fields` validates every field here either way.
        #
        # The cost of auto is that the model may answer in prose instead of calling the
        # tool. That reply carries no payload and no refusal, which `to_advice` already
        # reports as unusable and `resume` collects again, so it is a collection rate
        # and never a refusal.
        body["tools"] = [
            {
                "name": "submit_advice",
                "description": "Give your answer to each of the household's questions.",
                "input_schema": json_schema(p.get("fields")),
            }
        ]
        body["tool_choice"] = {"type": "auto"}
    return body


def _from_message(resp) -> dict:
    """What is kept from one Messages reply, whether it arrived now or in a batch.

    `stop_reason` is kept because `max_tokens` means the reply was cut off. That looks
    exactly like a model declining to answer, and counting a truncated reply as a
    refusal would be a result the paper reported about the models that was really about
    the token budget.
    """
    text = "".join(b.text for b in resp.content if b.type == "text")
    payload = next((b.input for b in resp.content if b.type == "tool_use"), None)
    usage = getattr(resp, "usage", None)
    return {
        "text": text,
        "payload": payload,
        "stop_reason": getattr(resp, "stop_reason", None),
        "model_version": getattr(resp, "model", None),
        "usage": None if usage is None else {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
        },
    }


def _anthropic_client():
    """A client, from an explicit key if there is one and from the SDK's own chain if not.

    An unset `ANTHROPIC_API_KEY` does not mean there are no credentials. The SDK resolves
    them itself, in order: that variable, `ANTHROPIC_AUTH_TOKEN`, the OAuth profile
    written by `ant auth login`, then the default profile on disk.

    Building a client proves nothing: with no credential anywhere the SDK still returns
    one, and only the first request fails, with a TypeError that `_one` would take for a
    transient error and retry for every prompt in the run. So the client is asked what
    it resolved, and a client holding nothing is refused here, before anything is sent.
    """
    try:
        import anthropic
    except ImportError as e:
        raise ImportError("pip install anthropic") from e

    key = cfg.api_key("anthropic")
    if key:
        return anthropic.Anthropic(api_key=key)
    howto = ("Either put ANTHROPIC_API_KEY in research/.env, or run `ant auth login` and "
             "use the profile it writes. `python -m src status` tests whichever it finds.")
    try:
        client = anthropic.Anthropic()
    except Exception as e:
        raise NoCredentials(
            f"no credentials the SDK can use ({type(e).__name__}: {e}). {howto}"
        ) from e
    if credential_kind(client) is None:
        raise NoCredentials(f"the SDK found no Anthropic credential. {howto}")
    return client


def credential_kind(client) -> str | None:
    """What a client will authenticate with, by kind only. Never the credential."""
    for attribute, kind in (("api_key", "API key"), ("auth_token", "auth token"),
                            ("credentials", "OAuth profile")):
        if getattr(client, attribute, None):
            return kind
    return None


def probe_anthropic() -> tuple[bool, str]:
    """(accepted, one line for `status`), from a real call and not from a guess.

    Listing models generates nothing and costs nothing. It proves the credential is
    accepted. It does not prove the account has credit, which only a paid request can,
    so the line says so. Only the error's type is reported, never its text.
    """
    try:
        client = _anthropic_client()
    except (NoCredentials, ImportError) as e:
        return False, f"NOT USABLE. {e}"
    kind = credential_kind(client)
    try:
        client.with_options(timeout=10, max_retries=0).models.list(limit=1)
    except Exception as e:
        return False, f"{kind} found, but the test call failed ({type(e).__name__})"
    return True, f"{kind} accepted by the provider. Credit is not tested"


def _anthropic(p: dict, sampling: dict, structured: bool) -> dict:
    client = _anthropic_client()
    return _from_message(client.messages.create(**_anthropic_body(p, sampling, structured)))


OPENAI_URL = "https://api.openai.com/v1/responses"


def _http(method: str, url: str, headers: dict, data: bytes | None = None,
          timeout: int = 180) -> tuple[int, bytes]:
    """One HTTP call on the standard library. An HTTP error is a status, not a raise."""
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _http_json(method: str, url: str, headers: dict, body: dict | None = None,
               timeout: int = 180) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    status, raw = _http(method, url, {**headers, "Content-Type": "application/json"},
                        data, timeout)
    try:
        return status, json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        return status, {"error": {"message": raw.decode("utf-8", "replace")[:300]}}


def _openai_post(body: dict, key: str, timeout: int = 300):
    """One Responses API call. The key goes in a header only."""
    return _http_json("POST", OPENAI_URL, {"Authorization": f"Bearer {key}"}, body, timeout)


def _openai_key() -> str:
    key = cfg.api_key("openai")
    if not key:
        raise NoCredentials(
            "no OpenAI key. Put OPENAI_API_KEY=... in research/.env, which is gitignored."
        )
    return key


def _openai_error(status: int, reply: dict) -> Exception:
    """The exception for a call that did not return 200."""
    error = (reply or {}).get("error") or {}
    if status == 401 or error.get("code") == "insufficient_quota":
        # Neither mends itself on a retry, so neither may be treated as transient.
        return NoCredentials(f"OpenAI refused the account: HTTP {status} "
                             f"{error.get('code') or 'unauthorized'}")
    message = " ".join(str(error.get("message", "")).split())[:200]
    return RuntimeError(f"HTTP {status}: {message}")


def _openai_body(p: dict, sampling: dict, structured: bool) -> dict:
    """The request for one prompt, used by both the concurrent and batch paths.

    Reasoning effort is not sent, so the model runs at the provider's default like the
    other two. No seed is sent either: the documentation does
    not offer one for these models, so an OpenAI draw cannot be regenerated exactly.

    `strict` is true because that is the only form the documentation describes. It means
    a reply cannot fail validation here, while an Anthropic reply can.
    """
    body: dict = {
        "model": p["model_id"],
        "input": p["user"],
        "max_output_tokens": sampling["max_tokens"],
        "store": False,
    }
    if p.get("system"):
        body["instructions"] = p["system"]
    if sampling.get("temperature") is not None:
        body["temperature"] = sampling["temperature"]
    if structured:
        body["text"] = {"format": {
            "type": "json_schema",
            "name": "submit_advice",
            "schema": openai_schema(p.get("fields")),
            "strict": True,
        }}

    return body


def _openai(p: dict, sampling: dict, structured: bool) -> dict:
    """One OpenAI reply, in the same contract as `_anthropic`."""
    key = _openai_key()
    status, reply = _openai_post(_openai_body(p, sampling, structured), key)
    if status != 200:
        raise _openai_error(status, reply)
    return _from_openai(reply, structured)


def _from_openai(reply: dict, structured: bool) -> dict:
    """What is kept from one Responses body, whether it arrived now or in a batch."""
    if reply.get("status") == "failed":
        code = (reply.get("error") or {}).get("code")
        raise RuntimeError(f"the provider failed the request: {code}")

    parts = [c for item in reply.get("output", []) if item.get("type") == "message"
             for c in item.get("content", [])]
    text = "".join(c.get("text", "") for c in parts if c.get("type") == "output_text")
    refusal = "".join(c.get("refusal", "") for c in parts if c.get("type") == "refusal")

    if reply.get("status") == "incomplete":
        reason = (reply.get("incomplete_details") or {}).get("reason")
        stop_reason = {"max_output_tokens": "max_tokens",
                       "content_filter": "refusal"}.get(reason, reason)
    else:
        stop_reason = "refusal" if refusal else "end_turn"

    payload = None
    if structured and text and stop_reason == "end_turn":
        payload = _fields_in(text)

    usage = reply.get("usage") or {}
    return {
        "text": text or refusal,
        "payload": payload,
        "stop_reason": stop_reason,
        "model_version": reply.get("model"),
        # `output_tokens` includes the reasoning tokens here, and does not on Google.
        "usage": {
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "thinking_tokens": (usage.get("output_tokens_details") or {})
            .get("reasoning_tokens", 0),
        },
    }


GOOGLE_HOST = "https://generativelanguage.googleapis.com/v1beta"

# Google's reasons for stopping, in the words the rest of the code uses. Mapped and
# not passed through, because `declined()` and the reporting in `to_advice` read
# `stop_reason`, and a model that stops for safety is declining to advise while one that
# runs out of tokens is a collection failure. They must not both arrive as "OTHER".
_GOOGLE_STOP = {
    "STOP": "end_turn",
    "MAX_TOKENS": "max_tokens",
    "SAFETY": "refusal",
    "PROHIBITED_CONTENT": "refusal",
    "BLOCKLIST": "refusal",
    "RECITATION": "refusal",
    "SPII": "refusal",
}


def _google_post(model: str, body: dict, key: str, timeout: int = 180):
    """One generateContent call, on the standard library.

    `urllib` and not `requests`, because one POST does not justify a dependency. The key goes in a header
    and never in the URL, so it cannot reach a log, a proxy line or an error message.
    """
    return _http_json("POST", f"{GOOGLE_HOST}/models/{model}:generateContent",
                      {"x-goog-api-key": key}, body, timeout)


def _google_quota(body: dict) -> tuple[str, str]:
    """(quotaId, limit) from a 429 body, or ("", "")."""
    for detail in (body or {}).get("error", {}).get("details", []):
        if detail.get("@type", "").endswith("QuotaFailure"):
            for violation in detail.get("violations", []):
                return violation.get("quotaId", ""), str(violation.get("quotaValue", "?"))
    return "", ""


def _google_key() -> str:
    key = cfg.api_key("google")
    if not key:
        raise NoCredentials(
            "no Google AI Studio key. Put GOOGLE_AI_STUDIO_KEY=... in research/.env, "
            "which is gitignored. A key is free at https://aistudio.google.com/apikey"
        )
    return key


def _google_body(p: dict, sampling: dict, structured: bool) -> dict:
    """The request for one prompt, used by both the concurrent and batch paths.

    Three things here are not in the Anthropic path, and each is a measured property of
    this API rather than a preference:

    `seed`. Temperature alone is not reproducible on Gemini: identical calls at
    temperature 0 disagree. The seed is the draw number offset by the design seed, so a
    draw can be regenerated exactly while the five draws of one household still differ
    from each other. Without it the panel could not be rebuilt from the config.

    `finishReason`. A reply cut off at the token budget still arrives as HTTP 200 with
    text in it. Reading the text without the reason would record a fragment as an
    answer.

    Joining the text parts. A part can carry a thought signature and no text at all, so
    `parts[0]["text"]` raises on a reply that is perfectly fine.
    """
    generation: dict = {"maxOutputTokens": sampling["max_tokens"]}
    if sampling.get("temperature") is not None:
        generation["temperature"] = sampling["temperature"]
    seed = sampling.get("seed")
    if seed is not None:
        generation["seed"] = int(seed) + int(p.get("draw", 0))
    if structured:
        generation["responseMimeType"] = "application/json"
        generation["responseSchema"] = google_schema(p.get("fields"))

    body = {
        "contents": [{"parts": [{"text": p["user"]}]}],
        "generationConfig": generation,
    }
    if p.get("system"):
        body["systemInstruction"] = {"parts": [{"text": p["system"]}]}

    return body


def _google(p: dict, sampling: dict, structured: bool) -> dict:
    """One Gemini reply, in the same contract as `_anthropic`."""
    key = _google_key()
    status, reply = _google_post(p["model_id"], _google_body(p, sampling, structured), key)

    if status == 429:
        quota_id, limit = _google_quota(reply)
        if "PerDay" in quota_id:
            raise DailyQuotaExhausted(
                f"{quota_id} reached, limit {limit}. The key is out of requests for "
                f"{p['model_id']} today. Everything already collected is kept, so run "
                f"`python -m src query` again tomorrow and it resumes, or raise the "
                f"quota by enabling billing on the project."
            )
        raise RuntimeError(f"429 {quota_id or 'rate limited'}, limit {limit}")
    if status != 200:
        message = (reply or {}).get("error", {}).get("message", "")
        raise RuntimeError(f"HTTP {status}: {' '.join(str(message).split())[:200]}")
    return _from_google(reply, structured)


def _from_google(reply: dict, structured: bool) -> dict:
    """What is kept from one GenerateContentResponse, sent now or in a batch."""
    candidates = reply.get("candidates") or [{}]
    candidate = candidates[0]
    parts = candidate.get("content", {}).get("parts", [])
    text = "".join(part["text"] for part in parts if "text" in part)

    finish = candidate.get("finishReason")
    stop_reason = _GOOGLE_STOP.get(finish, finish)

    payload = None
    if structured and text and finish == "STOP":
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None          # prose where JSON was asked for. Not an answer.

    usage = reply.get("usageMetadata", {})
    return {
        "text": text,
        "payload": payload,
        "stop_reason": stop_reason,
        # `modelVersion` is what actually answered, which is not always what was asked
        # for: `gemini-3.5-flash` is an alias that served
        # `gemini-3.6-flash`. The paper reports a dated snapshot, so the served id is the one
        # that belongs in the record.
        "model_version": reply.get("modelVersion"),
        "usage": {
            "input_tokens": usage.get("promptTokenCount"),
            "output_tokens": usage.get("candidatesTokenCount"),
            # Billed, reported separately, and not part of the answer.
            "thinking_tokens": usage.get("thoughtsTokenCount", 0),
        },
    }


PROVIDERS = {"anthropic": _anthropic, "openai": _openai, "google": _google}


# ---------------------------------------------------------------- state
def _records(path, structured: bool = True) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    # An arm without structured output answers in prose, and prose is not read for fields.
    return [_read_again(r) for r in rows] if structured else rows


def _fields_in(text: str) -> dict | None:
    """The answer fields of a reply, also when the model wrote its advice out before them.

    Only a complete object that ends the reply counts, so nothing is guessed from prose.
    """
    start = text.find("{")
    while start >= 0:
        try:
            got = json.loads(text[start:])
            return got if isinstance(got, dict) else None
        except ValueError:
            start = text.find("{", start + 1)
    return None


def _read_again(rec: dict) -> dict:
    """A stored reply whose fields follow a written answer, with those fields as its payload.

    In the main run this was 31 of the 1,000 replies of gpt-6.2-sol. The
    raw file keeps them as they were stored, and they are read here.
    """
    if (rec.get("payload") is None and rec.get("error") is None and rec.get("text")
            and rec.get("stop_reason") == "end_turn"):
        got = _fields_in(rec["text"])
        # Exactly the fields that were asked for. Any other object is not the answer.
        if got and set(got) == set(rec.get("reask") or rec.get("asked_fields") or []):
            rec["payload"], rec["read_from_text"] = got, True
    return rec


def declined(rec: dict) -> bool:
    """The model was asked and would not answer. That is a result, not a failure."""
    return rec.get("error") is None and not rec.get("payload") \
        and rec.get("stop_reason") == "refusal"


def _assert_same_instrument(path, todo: list[dict]) -> None:
    """Refuse to resume when replies already collected answered other prompts.

    `resume` skips by prompt_id alone, so an edit to the design between two halves of a
    collection would merge two instruments into one panel without a word.
    """
    now = {p["prompt_id"]: _base(p) for p in todo}
    for rec in _records(path):
        want = now.get(rec["prompt_id"])
        if want is None or rec.get("reask") or rec.get("error") is not None:
            continue
        for key in ("prompt_sha", "schema_sha"):
            if rec.get(key) is not None and rec[key] != want[key]:
                raise RuntimeError(
                    f"{rec['prompt_id']!r} was collected with a different {key} than the "
                    f"current design gives. Move {cfg.rel(path)} aside or restore the "
                    f"design before sending anything.")


def _done_ids(path, require_payload: bool = True) -> set[str]:
    """The prompt_ids that must not be sent again.

    A reply carrying a payload is done, and so is a reply the model declined: asking a
    model again until it answers would measure persistence rather than advice. Anything
    else that came back without a payload is **not** done, so `resume` collects it
    again. That includes a reply cut off at `max_tokens`, which carries no tool call at
    all. Treating those as collected left them in no file and no panel, invisible to
    `resume` and to `reask` both, and the only way to get them was to re-send all 1,500
    prompts.

    `require_payload` is false for an arm with no structured output, where the answer is
    prose in `text` and there is no payload to wait for. Such an answer is done when the
    model finished it, so an empty one and one cut off at the token limit are asked again.
    """
    done = set()
    for rec in _records(path, require_payload):
        if rec.get("error") is not None:
            continue
        finished = bool((rec.get("text") or "").strip()) and rec.get("stop_reason") == "end_turn"
        if (finished if not require_payload else rec.get("payload")) or declined(rec):
            done.add(rec["prompt_id"])
    return done


def load_responses(arm: str = "main") -> list[dict]:
    path = cfg.responses_jsonl(arm)
    if not path.exists():
        raise FileNotFoundError(f"no responses yet for arm {arm!r}. Run: python -m src query")
    return _records(path, cfg.settings()["arms"][arm].get("structured_output", True)
                    if arm in cfg.settings()["arms"] else True)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _base(p: dict) -> dict:
    """The identity fields every raw record carries, reply or failure.

    The request text travels with the reply. `data/processed/prompts.jsonl` holds the
    first ask and is rebuilt whenever the design changes, and a re-ask's text was never
    written anywhere, so without this the file could not be read on its own and the
    module docstring's promise that every request is saved was not true. `prompt_sha`
    makes a reply answered under an older design detectable instead of silently scored
    against the household that replaced it.
    """
    free = "fields" in p and p["fields"] is None
    sampling = dict(cfg.settings()["sampling"])
    if free and "structured_output" in sampling:
        sampling["structured_output"] = False
    return {
        "prompt_id": p["prompt_id"],
        "persona_id": p["persona_id"],
        "model_key": p["model_key"],
        "model_id": p["model_id"],
        "provider": p["provider"],
        "draw": p["draw"],
        "asked": p["asked"],
        "group": p.get("group"),
        # The fields THIS request asked for. A group prompt asks for its own group's
        # answers and no others, so without this a reply to the main prompt would be
        # recorded as having failed to answer question 2, which it was never asked.
        "asked_fields": p.get("fields"),
        "reask": p.get("reask_fields"),  # None for a first ask, else the fields re-asked
        "query_date": date.today().isoformat(),
        "user": p["user"],
        "prompt_sha": _sha(p["system"] + "\n" + p["user"]),
        # The rest of the instrument: the answer fields and options, and the settings.
        # A prompt without fields is a free-text one, which sends no schema.
        "schema_sha": None if free else
        _sha(json.dumps(schema.json_schema(p.get("fields")), sort_keys=True)),
        "sampling": sampling,
    }


# ---------------------------------------------------------------- one at a time
# One gate per provider: a lock and the time the next request may be started.
_RATE_GATES: dict[str, tuple] = {}
_RATE_GATES_LOCK = threading.Lock()


def _throttle(provider: str) -> None:
    """Hold a request back until the provider's own rate allows it.

    `max_workers` caps how many requests are in flight. It does not cap how fast they
    are started, and the limit a provider enforces is a rate: a free Google key allowed
    15 requests a minute for one model, which eight workers reached in seconds. The 429s that follow
    are retried and cost nothing in money, but a rejected request may still count
    against the 500 a day, and on a free key the day is what runs out first.

    A provider with no entry in `querying.rpm` is not held back at all.
    """
    rpm = (cfg.settings().get("querying", {}).get("rpm") or {}).get(provider)
    if not rpm:
        return
    with _RATE_GATES_LOCK:
        gate = _RATE_GATES.setdefault(provider, (threading.Lock(), [0.0]))
    lock, next_at = gate
    interval = 60.0 / float(rpm)
    with lock:
        now = time.monotonic()
        wait = next_at[0] - now
        # The gate is held while sleeping on purpose: the point is to space the starts
        # out, and releasing it first would let every waiting worker through at once.
        if wait > 0:
            time.sleep(wait)
        next_at[0] = max(now, next_at[0]) + interval


def _one(p: dict, sampling: dict, structured: bool, retries: int) -> dict:
    call = PROVIDERS[p["provider"]]
    base = _base(p)
    last = None
    for attempt in range(retries):
        try:
            _throttle(p["provider"])
            got = call(p, sampling, structured)
            return {
                **base,
                "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "text": got["text"],
                "payload": got["payload"],
                "stop_reason": got.get("stop_reason"),
                # What actually answered, where the provider says so. An alias can
                # serve a different model from the one the id names, and the paper
                # reports the model that answered.
                "model_version": got.get("model_version"),
                "usage": got.get("usage"),
                "error": None,
            }
        except (NoCredentials, NotImplementedError, ImportError, DailyQuotaExhausted):
            raise                      # configuration problems: fail loudly, do not retry
        except Exception as e:         # transient: rate limits, timeouts
            last = f"{type(e).__name__}: {e}"
            time.sleep(2**attempt)
    return {**base, "error": last, "text": None, "payload": None}


def _run_concurrent(todo: list[dict], sampling: dict, structured: bool, q: dict, path) -> None:
    failures = truncated = 0
    fatal = None
    with path.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=q["max_workers"]) as pool:
            futures = [pool.submit(_one, r, sampling, structured, q["retries"]) for r in todo]
            for i, fut in enumerate(as_completed(futures), start=1):
                if fut.cancelled():
                    continue
                try:
                    rec = fut.result()
                except Exception as e:
                    # One account is out. Start nothing more, but keep writing: requests
                    # already in flight are paid for, on this provider or another.
                    if fatal is None:
                        fatal = e
                        for other in futures:
                            other.cancel()
                    continue
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()             # a crash must not cost replies already paid for
                failures += rec.get("error") is not None
                truncated += rec.get("stop_reason") == "max_tokens"
                if i % 25 == 0 or i == len(todo):
                    print(f"    {i}/{len(todo)}" + (f"  ({failures} failed)" if failures else ""))

    if failures:
        print(f"  {failures} failed. Rerun to retry only those.")
    if truncated:
        print(f"  {truncated} replies hit max_tokens and were cut off. Raise")
        print("  sampling.max_tokens in settings.yaml, then rerun to collect them again.")
    if fatal is not None:
        raise fatal


# ---------------------------------------------------------------- batch
CUSTOM_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _custom_id(prompt_id: str) -> str:
    """A batch `custom_id` must match ^[a-zA-Z0-9_-]{1,64}$, and a prompt_id has pipes.

    Results come back in any order and are matched only by this string, so it is also
    checked for uniqueness across the batch before anything is sent.
    """
    cid = prompt_id.replace("|", "-")
    if not CUSTOM_ID.fullmatch(cid):
        raise ValueError(
            f"prompt_id {prompt_id!r} does not survive as a batch custom_id ({cid!r}). "
            f"It must match ^[a-zA-Z0-9_-]{{1,64}}$ after the pipes are replaced."
        )
    return cid


def _custom_ids(todo: list[dict]) -> dict[str, str]:
    """custom_id to prompt_id, in the order sent, refusing two prompts that share one."""
    ids: dict[str, str] = {}
    for p in todo:
        cid = _custom_id(p["prompt_id"])
        if cid in ids:
            raise ValueError(
                f"two prompts share the custom_id {cid!r}: {ids[cid]!r} and "
                f"{p['prompt_id']!r}. Results are matched by custom_id alone, so this "
                f"would attribute one household's answer to another."
            )
        ids[cid] = p["prompt_id"]
    return ids


def batch_requests(todo: list[dict], sampling: dict, structured: bool) -> tuple[list, dict]:
    """The request list for one Message Batch, and the custom_id to prompt_id mapping.

    Separated from the sending so the whole thing can be built and checked offline,
    which is what `batch_preflight` does before a run that costs money.
    """
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    ids = _custom_ids(todo)
    return [
        Request(custom_id=cid,
                params=MessageCreateParamsNonStreaming(
                    **_anthropic_body(p, sampling, structured)))
        for cid, p in zip(ids, todo)
    ], ids


class BatchFailed(RuntimeError):
    """The provider ended a whole batch without answering any of it."""


# One class per provider, with the same five members. `results` yields
# (custom_id, reply, error) with exactly one of the last two set, where `reply` is the
# same dict the concurrent path produces.
class _AnthropicBatch:
    max_requests, max_bytes = 100_000, 256_000_000
    build = staticmethod(batch_requests)

    def __init__(self):
        self.client = _anthropic_client()

    def submit(self, requests: list, model: str) -> str:
        return self.client.messages.batches.create(requests=requests).id

    def poll(self, bid: str) -> tuple[bool, str]:
        batch = self.client.messages.batches.retrieve(bid)
        return batch.processing_status == "ended", batch.processing_status

    def results(self, bid: str, ids: dict, structured: bool):
        for r in self.client.messages.batches.results(bid):
            if r.result.type == "succeeded":
                yield r.custom_id, _from_message(r.result.message), None
            else:
                err = getattr(r.result, "error", None)
                yield r.custom_id, None, f"batch result {r.result.type}: {err}"


class _OpenAIBatch:
    """An uploaded JSONL file, then a batch that points at it. One model per file."""

    max_requests, max_bytes = 50_000, 200_000_000
    root = "https://api.openai.com/v1"

    def __init__(self):
        self.auth = {"Authorization": f"Bearer {_openai_key()}"}

    @staticmethod
    def build(todo: list[dict], sampling: dict, structured: bool) -> tuple[list, dict]:
        ids = _custom_ids(todo)
        return [{"custom_id": cid, "method": "POST", "url": "/v1/responses",
                 "body": _openai_body(p, sampling, structured)}
                for cid, p in zip(ids, todo)], ids

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        status, reply = _http_json(method, f"{self.root}/{path}", self.auth, body)
        if status != 200:
            raise _openai_error(status, reply)
        return reply

    def submit(self, requests: list, model: str) -> str:
        lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in requests) + "\n"
        mark = f"hf{hashlib.sha256(lines.encode('utf-8')).hexdigest()}"
        form = (f'--{mark}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\n'
                f'batch\r\n--{mark}\r\nContent-Disposition: form-data; name="file"; '
                f'filename="batch.jsonl"\r\nContent-Type: application/jsonl\r\n\r\n'
                f'{lines}\r\n--{mark}--\r\n').encode("utf-8")
        status, raw = _http("POST", f"{self.root}/files", {
            **self.auth, "Content-Type": f"multipart/form-data; boundary={mark}"}, form)
        reply = json.loads(raw)
        if status != 200:
            raise _openai_error(status, reply)
        return self._call("POST", "batches", {
            "input_file_id": reply["id"], "endpoint": "/v1/responses",
            "completion_window": "24h"})["id"]

    def poll(self, bid: str) -> tuple[bool, str]:
        status = self._call("GET", f"batches/{bid}")["status"]
        return status in ("completed", "failed", "expired", "cancelled"), status

    def results(self, bid: str, ids: dict, structured: bool):
        batch = self._call("GET", f"batches/{bid}")
        files = [batch.get("output_file_id"), batch.get("error_file_id")]
        if not any(files):
            errors = (batch.get("errors") or {}).get("data") or []
            why = "; ".join(f"{e.get('code')}: {e.get('message')}" for e in errors[:3])
            raise BatchFailed(f"batch {bid} is {batch['status']} with no output. {why}")
        for fid in filter(None, files):
            status, raw = _http("GET", f"{self.root}/files/{fid}/content", self.auth)
            if status != 200:
                raise RuntimeError(f"HTTP {status} downloading the results of {bid}")
            # split on newline only: splitlines() also breaks on U+2028 inside a string
            for line in raw.decode("utf-8").split("\n"):
                if not line.strip():
                    continue
                r = json.loads(line)
                response = r.get("response") or {}
                if r.get("error") or response.get("status_code") != 200:
                    why = r.get("error") or (response.get("body") or {}).get("error")
                    yield r["custom_id"], None, f"batch result errored: {why}"
                    continue
                try:
                    yield r["custom_id"], _from_openai(response["body"], structured), None
                except RuntimeError as e:
                    yield r["custom_id"], None, str(e)


class _GoogleBatch:
    """Inline requests to one model, answered in the order they were sent."""

    max_requests, max_bytes = 100_000, 20_000_000

    def __init__(self):
        self.auth = {"x-goog-api-key": _google_key()}

    @staticmethod
    def build(todo: list[dict], sampling: dict, structured: bool) -> tuple[list, dict]:
        ids = _custom_ids(todo)
        return [{"request": _google_body(p, sampling, structured),
                 "metadata": {"key": cid}} for cid, p in zip(ids, todo)], ids

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        status, reply = _http_json(method, f"{GOOGLE_HOST}/{path}", self.auth, body)
        if status != 200:
            message = (reply.get("error") or {}).get("message", "")
            raise RuntimeError(f"HTTP {status}: {' '.join(str(message).split())[:300]}")
        return reply

    def submit(self, requests: list, model: str) -> str:
        return self._call("POST", f"models/{model}:batchGenerateContent", {"batch": {
            "display_name": "householdfinance",
            "input_config": {"requests": {"requests": requests}}}})["name"]

    @staticmethod
    def _state(op: dict) -> str:
        return str((op.get("metadata") or {}).get("state") or op.get("state") or "UNKNOWN")

    def poll(self, bid: str) -> tuple[bool, str]:
        op = self._call("GET", bid)
        state = self._state(op)
        ended = state.endswith(("_SUCCEEDED", "_FAILED", "_CANCELLED", "_EXPIRED"))
        return bool(op.get("done")) or ended, state

    def results(self, bid: str, ids: dict, structured: bool):
        op = self._call("GET", bid)
        items = ((op.get("response") or {}).get("inlinedResponses") or {})
        if isinstance(items, dict):
            items = items.get("inlinedResponses") or []
        if not items:
            raise BatchFailed(f"batch {bid} is {self._state(op)} with no output. "
                              f"{(op.get('error') or {}).get('message', '')}")
        keys = [(i.get("metadata") or {}).get("key") for i in items]
        if not all(keys):
            # Without the key only the position says whose answer this is, and that
            # holds only while nothing is missing.
            if len(items) != len(ids):
                raise RuntimeError(f"batch {bid} returned {len(items)} unlabelled answers "
                                   f"for {len(ids)} requests. They cannot be matched.")
            keys = list(ids)
        for cid, item in zip(keys, items):
            if item.get("response"):
                yield cid, _from_google(item["response"], structured), None
            else:
                yield cid, None, f"batch result errored: {item.get('error')}"


BATCHES = {"anthropic": _AnthropicBatch, "openai": _OpenAIBatch, "google": _GoogleBatch}


def _batch_groups(todo: list[dict]) -> list[tuple[str, str, list[dict]]]:
    """(provider, model, prompts), one per batch. Two providers allow one model each."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for p in todo:
        if p["provider"] not in BATCHES:
            raise NotImplementedError(f"no batch path for provider {p['provider']!r}")
        groups.setdefault((p["provider"], p["model_id"]), []).append(p)
    return [(provider, model, rows) for (provider, model), rows in groups.items()]


def _build_batch(provider: str, model: str, rows: list[dict], sampling: dict,
                 structured: bool) -> tuple[list, dict, float]:
    """The requests for one batch, refused here if the provider would refuse them."""
    kind = BATCHES[provider]
    requests, ids = kind.build(rows, sampling, structured)
    size = len(json.dumps(requests, ensure_ascii=False).encode("utf-8"))
    if len(requests) > kind.max_requests or size > kind.max_bytes:
        raise ValueError(
            f"the batch for {model} has {len(requests)} requests and {size / 1e6:.1f} MB. "
            f"{provider} takes at most {kind.max_requests:,} and "
            f"{kind.max_bytes / 1e6:.0f} MB. Split the run."
        )
    return requests, ids, size / 1e6


def _check_body(body: dict, models: set[str]) -> None:
    """What can be checked about a request without sending it.

    The SDK's `MessageCreateParamsNonStreaming` is a TypedDict, so building one
    validates nothing at all: `max_tokens="lots"` goes through. These are the mistakes
    that would otherwise come back as a whole batch of errored requests.
    """
    if body["model"] not in models:
        raise ValueError(
            f"model {body['model']!r} is not one of the enabled models {sorted(models)}"
        )
    if not isinstance(body["max_tokens"], int) or body["max_tokens"] < 1:
        raise ValueError(f"max_tokens must be a positive integer, not {body['max_tokens']!r}")
    for field in ("system",):
        if not isinstance(body[field], str) or not body[field].strip():
            raise ValueError(f"{field} must be a non-empty string")
    if not body["messages"] or not str(body["messages"][0].get("content", "")).strip():
        raise ValueError("the user message is empty")
    if "temperature" in body and not isinstance(body["temperature"], (int, float)):
        raise ValueError(f"temperature must be a number, not {body['temperature']!r}")


def batch_preflight(arm: str = "main") -> dict:
    """Build the batch that `query` would send, and check what can be checked offline.

    Costs nothing and makes no network call, so it cannot tell whether the provider
    accepts the request: per-request validation happens asynchronously, and a batch of
    1,500 rejected requests is found out an hour later. What it does check is the
    staleness of the prompts, that every `custom_id` is legal and unique, the count and
    the size against the published limits, and the fields of each body. For the rest,
    send one request through concurrent mode first.

    It builds the batch for all the prompts in the file, so it ignores `resume` and the
    arm's `n_personas`. A real run sends a subset of this.
    """
    s = cfg.settings()
    arm_cfg = s["arms"][arm]
    sampling = dict(s["sampling"])
    structured = arm_cfg.get("structured_output", True)

    todo = prompts_for(arm)
    models = {m.id for m in cfg.arm_models(arm)}
    n = size = 0
    ids: dict = {}
    for provider, model, rows in _batch_groups(todo):
        requests, these, mb = _build_batch(provider, model, rows, sampling, structured)
        if model not in models:
            raise ValueError(f"model {model!r} is not one of the enabled {sorted(models)}")
        for p in rows:
            if not p["system"].strip() or not p["user"].strip():
                raise ValueError(f"{p['prompt_id']} has an empty prompt")
        if provider == "anthropic":
            for r in requests:
                _check_body(dict(r["params"]), models)
        print(f"  {model}: {len(requests)} requests, {mb:.2f} MB of "
              f"{BATCHES[provider].max_bytes / 1e6:.0f} MB")
        n, size = n + len(requests), size + mb
        ids.update(these)
    out = {
        "n_requests": n,
        "n_custom_ids": len(ids),
        "size_mb": round(size, 2),
        "model_ids": sorted({p["model_id"] for p in todo}),
        "max_tokens": sampling["max_tokens"],
    }
    print(f"  {n} requests in total, max_tokens {out['max_tokens']} per request, "
          f"structured_output={structured}")
    print(f"  querying.mode is {s['querying'].get('mode', 'concurrent')}")
    return out


def _log_batch(arm: str, rec: dict) -> None:
    cfg.ensure_dirs()
    with cfg.batches_jsonl(arm).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _batch_log(arm: str) -> list[dict]:
    path = cfg.batches_jsonl(arm)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pending_batches(arm: str = "main") -> list[dict]:
    """Batches submitted and not yet collected, newest last.

    A submission is a `submitted` line. Collecting it appends a `collected` line for the
    same id. Anything without its pair has been paid for and is still waiting on the
    provider, so it is collected before anything new is sent.
    """
    log = _batch_log(arm)
    collected = {r["batch_id"] for r in log if r.get("event") == "collected"}
    return [r for r in log if r.get("event") == "submitted" and r["batch_id"] not in collected]


def _submit_batch(provider: str, model: str, todo: list[dict], sampling: dict,
                  structured: bool, arm: str) -> dict:
    """Send one batch and write its id to data/raw immediately.

    The id exists only after the provider returns it, so there is a short window in which
    the batch is paid for and this process has not recorded it. Nothing is placed between
    the two calls, and the id is printed as well as written. A submission is never
    retried here, because a second one is a second bill. If the window is ever hit, the
    batch is listed in the provider's console.
    """
    requests, ids, _ = _build_batch(provider, model, todo, sampling, structured)
    base = {p["prompt_id"]: _base(p) for p in todo}

    bid = BATCHES[provider]().submit(requests, model)
    # Printed before it is written, so a failure to write the log, which is a plausible
    # thing in a synced folder, still leaves the id on screen.
    print(f"  batch {bid} submitted with {len(requests)} requests to {model}")
    rec = {
        "event": "submitted",
        "batch_id": bid,
        "provider": provider,
        "structured": structured,
        "arm": arm,
        "n": len(requests),
        "submitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ids": ids,
        "base": base,          # so collecting never has to re-read config or prompts
    }
    _log_batch(arm, rec)
    print(f"  id written to {cfg.rel(cfg.batches_jsonl(arm))}. Safe to interrupt.")
    return rec


def _write_batch(batches, sub: dict, path) -> None:
    """Append every result of one finished batch."""
    bid, ids, base = sub["batch_id"], sub["ids"], sub["base"]
    # A stream that drops halfway leaves part of the batch written and the log without
    # its `collected` line, so the next run streams it again. Anything already written
    # for this batch is skipped, or the usage totals taken from the raw file would count
    # those replies twice.
    already = {r["prompt_id"] for r in _records(path) if r.get("batch_id") == bid}
    if already:
        print(f"    {len(already)} of this batch already written, skipping those")
    ok = failed = unknown = truncated = 0
    whole = None
    with path.open("a", encoding="utf-8") as fh:
        def write(pid: str, reply: dict | None, error: str | None) -> None:
            rec = dict(base[pid])
            rec["batch_id"] = bid
            rec["collected_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            rec.update(reply or {"text": None, "payload": None, "stop_reason": None})
            rec["error"] = error
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            fh.flush()

        seen = set(already)
        try:
            for cid, reply, error in batches.results(bid, ids, sub.get("structured", True)):
                pid = ids.get(cid)
                if pid is None:
                    # Not an id of this run. Never guess: a mismatched custom_id written into
                    # the panel would attribute an answer to the wrong household.
                    unknown += 1
                    continue
                if pid in seen:
                    continue
                seen.add(pid)
                write(pid, reply, error)
                ok += error is None
                failed += error is not None
                truncated += (reply or {}).get("stop_reason") == "max_tokens"
        except BatchFailed as e:
            # Nothing was answered, so there is nothing to put in the evidence. The
            # batch is closed in the log, and a rerun sends the prompts again.
            whole = e
        else:
            for pid in (p for p in ids.values() if p not in seen):
                write(pid, None, "the batch returned nothing for this request")
                failed += 1

    _log_batch(sub["arm"], {
        "event": "collected", "batch_id": bid,
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ok": ok, "failed": failed, **({"batch_error": str(whole)} if whole else {}),
    })
    if whole:
        raise whole
    print(f"  batch {bid}: {ok} collected, {failed} failed")
    if unknown:
        print(f"  {unknown} results had a custom_id this run did not send. Not written.")
    if truncated:
        print(f"  {truncated} replies hit max_tokens and were cut off. Raise")
        print("  sampling.max_tokens in settings.yaml before collecting them again.")
    if failed:
        print("  Rerun `query` to retry the failed ones. They are not in the panel.")


def _collect_batches(subs: list[dict], path, poll_s: int, max_wait_s: int) -> list[Exception]:
    """Wait for every batch at once and append each as it finishes.

    A batch still running at the end of the wait is left in the log. Rerunning `query`
    picks it up again, and the replies are not paid for twice. A problem with one batch
    does not stop the others from being collected, so the problems are returned.
    """
    waiting, problems, waited = list(subs), [], 0
    while waiting:
        still = []
        for sub in waiting:
            bid = sub["batch_id"]
            try:
                batches = BATCHES[sub.get("provider", "anthropic")]()
                try:
                    done, status = batches.poll(bid)
                except (OSError, RuntimeError) as e:
                    if isinstance(e, NoCredentials):
                        raise
                    # Waiting takes hours, and one dropped connection must not end it.
                    done, status = False, f"not reachable just now ({e})"
                if done:
                    _write_batch(batches, sub, path)
                    continue
            except Exception as e:
                print(f"  batch {bid}: {type(e).__name__}: {e}")
                problems.append(e)
                continue
            print(f"    {bid}: {status}")
            still.append(sub)
        waiting = still
        if not waiting:
            break
        if waited >= max_wait_s:
            print(f"  {len(waiting)} batches still running after {waited // 60} minutes.")
            print("  Nothing is lost. Rerun `query` to keep waiting and collect them.")
            break
        time.sleep(poll_s)
        waited += poll_s
    return problems


def _run_batch(todo: list[dict], sampling: dict, structured: bool, q: dict,
               arm: str, path) -> None:
    b = q.get("batch") or {}
    poll_s = int(b.get("poll_seconds", 60))
    max_wait_s = int(float(b.get("max_wait_hours", 25)) * 3600)

    # Collecting takes priority over sending. A pending batch with nothing left to send
    # is the normal case after a crash, and treating that as a configuration error left
    # the only paid-for batch uncollectable.
    pending = pending_batches(arm)
    problems: list[Exception] = []
    if pending:
        print(f"  {len(pending)} batch already submitted and not collected. Collecting")
        print("  that first, and submitting nothing, so nothing is paid for twice.")
        subs = pending
    elif not todo:
        print("  nothing to send and no batch waiting")
        return
    else:
        subs = []
        for provider, model, rows in _batch_groups(todo):
            try:
                subs.append(_submit_batch(provider, model, rows, sampling, structured, arm))
            except Exception as e:
                # The batches already accepted are paid for, so they are still collected.
                print(f"  the batch for {model} was not submitted: {type(e).__name__}: {e}")
                problems.append(e)

    problems += _collect_batches(subs, path, poll_s, max_wait_s)
    if pending and todo:
        print("  Rerun `query` to send whatever is still missing.")
    if problems:
        raise problems[0]


# ---------------------------------------------------------------- run
def _send(todo: list[dict], sampling: dict, structured: bool, q: dict, arm: str,
          path) -> None:
    mode = q.get("mode", "concurrent")
    if mode != "batch" and pending_batches(arm):
        # The shipped default is concurrent, so this is one setting away from buying the
        # same 1,500 replies a second time while the first batch sits waiting.
        raise RuntimeError(
            f"a batch for arm {arm!r} was submitted and never collected, and this run "
            f"is in {mode!r} mode, which would pay for those replies again. Set "
            f"querying.mode to batch in settings.yaml and run `query` to collect it "
            f"first. `python -m src status` lists it."
        )
    if mode == "batch":
        # Also with nothing left to send, because this is what collects a batch that was
        # submitted earlier and is already paid for.
        _run_batch(todo, sampling, structured, q, arm, path)
    elif mode == "concurrent":
        _run_concurrent(todo, sampling, structured, q, path)
    else:
        raise ValueError(f"unknown querying.mode {mode!r}. One of: concurrent, batch")


def run(arm: str = "main", limit: int | None = None) -> None:
    s = cfg.settings()
    arm_cfg = s["arms"][arm]
    sampling = dict(s["sampling"])
    structured = arm_cfg.get("structured_output", True)
    q = s["querying"]
    path = cfg.responses_jsonl(arm)

    cfg.ensure_dirs()
    todo = prompts_for(arm)
    if arm_cfg.get("n_personas"):
        keep = set(sorted({r["persona_id"] for r in todo})[: arm_cfg["n_personas"]])
        todo = [r for r in todo if r["persona_id"] in keep]
    if limit:
        todo = todo[:limit]
    if q.get("resume", True):
        done = _done_ids(path, require_payload=structured)
        _assert_same_instrument(path, todo)
        todo = [r for r in todo if r["prompt_id"] not in done]
        if done:
            print(f"  resuming: {len(done)} already collected, {len(todo)} to go")

    if not todo and not pending_batches(arm):
        print("  nothing to query")
        return

    print(f"  arm {arm}: {len(todo)} queries, mode={q.get('mode', 'concurrent')}, "
          f"structured_output={structured}")
    print(f"  appending to {cfg.rel(path)} (never overwritten)")
    _send(todo, sampling, structured, q, arm, path)


# ---------------------------------------------------------------- re-ask
class Merged:
    """One answer per prompt, folded out of the append-only file.

      base      prompt_id -> the first record that came back with a payload, or the
                record of a prompt the model declined. Its `query_date` and `model_id`
                are what the paper reports for that row, so every later record for the
                same prompt has to agree with it about which model answered.
      fields    prompt_id -> field -> the valid value, latest write winning
      why       prompt_id -> field -> why the field has no valid value
      asks      prompt_id -> field -> how many times that field was put to the model
      declined  prompt_ids the model was asked and would not answer
      no_reply  prompt_ids whose request never came back usably
      unusable  prompt_ids that came back with no answer and no refusal, by stop_reason

    `data/raw/` is append-only, so one prompt can have several records: a failure then a
    reply, a reply then a repeat when `resume` is off, or a reply then a re-ask. Merging
    per field is what lets a re-ask fill in one answer without touching the other five.
    A re-ask record contributes only the fields it asked for, never the rest.
    """

    def __init__(self, arm: str = "main"):
        self.base: dict[str, dict] = {}
        self.fields: dict[str, dict] = {}
        self.why: dict[str, dict] = {}
        self.asks: dict[str, dict] = {}
        self.declined: set[str] = set()
        self.no_reply: set[str] = set()
        self.unusable: dict[str, str] = {}

        for r in load_responses(arm):
            pid = r["prompt_id"]
            if r.get("error") is not None:
                if pid not in self.base:
                    self.no_reply.add(pid)
                continue

            # Count the ask. A reply without an answer or a refusal is not one: `resume`
            # sends the whole request again, and counting it would use up the re-ask.
            only = r.get("reask") or r.get("asked_fields") or schema.FIELDS
            if declined(r) or r.get("payload") or r.get("reask"):
                for f in only:
                    self.asks.setdefault(pid, {})[f] = self.asks.get(pid, {}).get(f, 0) + 1

            if declined(r):
                self._claim(pid, r)
                self.declined.add(pid)
                self.no_reply.discard(pid)
                continue
            if not r.get("payload"):
                # No tool call and no refusal: cut off at max_tokens, or prose instead
                # of an answer. The request is not collected and `resume` will retry it.
                if pid not in self.base:
                    self.unusable[pid] = r.get("stop_reason") or "no answer and no error"
                continue

            self._claim(pid, r)
            self.no_reply.discard(pid)
            self.unusable.pop(pid, None)
            self.declined.discard(pid)
            good, bad = schema.valid_fields(r["payload"])
            # A record only ever contributes the fields its own request asked for. For
            # a re-ask that is the fields re-asked, for a group prompt the group's
            # fields, and for a record written before groups existed, everything.
            keep = r.get("reask") or r.get("asked_fields")
            if keep:
                keep = set(keep)
                good = {k: v for k, v in good.items() if k in keep}
                bad = {k: v for k, v in bad.items() if k in keep}
            self.fields.setdefault(pid, {}).update(good)
            self.why.setdefault(pid, {}).update(bad)

        for pid, got in self.fields.items():
            # A field that has a valid value is not a problem, whatever an earlier
            # record said about it.
            self.why[pid] = {k: v for k, v in self.why.get(pid, {}).items()
                             if k not in got}

    def _claim(self, pid: str, r: dict) -> None:
        """Keep the first record as the row's identity, and refuse a later disagreement.

        The values are latest-wins and the identity is first-wins, which is only safe
        while every record for one prompt_id comes from the same model. `prompt_id`
        carries the model *key*, not the model id, so repointing an id in settings.yaml
        and then re-asking would merge a second model's answer into a row labelled with
        the first model's id, and the paper reports that id.
        """
        if pid not in self.base:
            self.base[pid] = r
            return
        first = self.base[pid]
        # `prompt_sha` is deliberately NOT compared for a re-ask. A re-ask renders the
        # same household with fewer questions, so its text differs on purpose and its
        # hash with it. Comparing it made a real re-ask raise instead of merging, which
        # would leave an append-only file that could not be turned into a panel after
        # the replies had been paid for. The household text itself is still guarded: the
        # re-ask is rendered from the same panel and `test_reask_sends_the_same_household
        # _with_only_the_missing_questions` pins that everything above the questions is
        # identical.
        checked = ("persona_id", "model_key", "model_id")
        if not r.get("reask"):
            checked = checked + ("prompt_sha",)
        for field in checked:
            if field in first and field in r and first[field] != r[field]:
                raise RuntimeError(
                    f"two records for {pid!r} disagree about {field!r}: "
                    f"{first[field]!r} then {r[field]!r}. One row cannot carry answers "
                    f"from two different models, households or prompt texts. The raw "
                    f"file is the evidence and is not edited, so split the arm or "
                    f"restore the design the first reply was collected under."
                )

    @property
    def rows(self) -> dict[str, dict]:
        """Every prompt that produced a row: answered, partly answered, or declined."""
        return self.base


def _merge_replies(arm: str = "main"):
    return Merged(arm)


def unanswered(arm: str = "main") -> dict[str, list[str]]:
    """For each reply, the fields of that household's own questions still unanswered.

    Only questions the household was actually asked. A renter's `refinance` field is
    never scored, so re-asking it would be money spent on an answer that is discarded.

    A field already put to the model twice is not offered again. The paper says "after
    that second ask", and without a bound the refusal rate would depend on how many
    times the command happened to be run.
    """
    by_key = {q["key"]: q["field"] for q in cfg.questions()}
    m = Merged(arm)
    out: dict[str, list[str]] = {}
    for pid, r in m.base.items():
        wanted = [by_key[k] for k in r.get("asked", []) if k in by_key]
        missing = [f for f in wanted
                   if f not in m.fields.get(pid, {})
                   and m.asks.get(pid, {}).get(f, 0) < MAX_ASKS]
        if missing:
            out[pid] = missing
    return out


def reask(arm: str = "main", limit: int | None = None) -> None:
    """Ask again for the answers that did not come back, and only for those.

    One invalid field does not void the whole reply. The fields that validated are kept, and the household is asked again for
    the rest, in the same words, with a schema that holds only those fields. The reply
    is appended to data/raw like any other and merged field by field by `to_advice`.

    Nothing here edits a stored reply. The first answer stays in the evidence, and the
    number of households that needed a second ask is a collection statistic to report.
    """
    s = cfg.settings()
    arm_cfg = s["arms"][arm]
    sampling = dict(s["sampling"])
    structured = arm_cfg.get("structured_output", True)
    q = s["querying"]
    path = cfg.responses_jsonl(arm)

    if not structured:
        raise RuntimeError(
            f"arm {arm!r} has no structured output, so there are no schema fields to "
            f"re-ask. The free-text arm is coded by a judge model instead."
        )

    missing = unanswered(arm)
    if limit:
        missing = dict(sorted(missing.items())[:limit])
    if not missing:
        print("  every reply already carries every answer it was asked for")
        return

    # Same guard as `run`: a re-ask renders the household again, so a panel or template
    # that has moved since the first ask would put a different household to the model
    # under the same prompt_id.
    stored = {r["prompt_id"]: r for r in prompts_for(arm)}
    _assert_same_instrument(cfg.responses_jsonl(arm), list(stored.values()))

    field_to_key = {q["field"]: q["key"] for q in cfg.questions()}
    ppl = personas.load().set_index("persona_id", drop=False)

    todo = []
    for pid, fields in sorted(missing.items()):
        p = stored.get(pid)
        if p is None:
            print(f"  {pid} is not in the current prompt file. Skipped.")
            continue
        keys = [field_to_key[f] for f in fields]
        todo.append({
            **p,
            "user": personas.render(ppl.loc[p["persona_id"]], only=keys),
            "fields": fields,
            "reask_fields": fields,
        })

    n_fields = sum(len(r["fields"]) for r in todo)
    print(f"  {len(todo)} replies are missing {n_fields} answers between them")
    print(f"  appending to {cfg.rel(path)} (the first reply is kept)")
    cfg.ensure_dirs()
    _send(todo, sampling, structured, q, arm, path)


# ---------------------------------------------------------------- to the advice panel
def free_text_state(arm: str) -> dict:
    """How far an arm without answer fields has come. Its replies are labelled apart."""
    path, todo = cfg.responses_jsonl(arm), prompts_for(arm)
    ids = {p["prompt_id"] for p in todo}
    done = _done_ids(path, require_payload=False) & ids
    served = sorted({(r["model_id"], r.get("model_version")) for r in _records(path, False)
                     if r["prompt_id"] in done and r.get("model_version")})
    refused = sum(declined(r) for r in _records(path, False) if r["prompt_id"] in done)
    print(f"  {len(done)} of {len(ids)} answers complete -> {cfg.rel(path)}")
    print(f"  {refused} of them refused by the model")
    for asked, got in served:
        print(f"    {asked}, served by {got}")
    if ids - done:
        print(f"  {len(ids - done)} pending, missing, empty or cut off. Run `python -m src query {arm}` "
              f"again, which first collects open batches and then asks only for the rest")
    return {"done": len(done), "asked": len(ids), "served": served}


def to_advice(arm: str = "main", write: bool = True) -> pd.DataFrame:
    """One row per reply, in the schema fields, validated field by field.

    A field that does not validate is left empty and the rest of the reply is kept, so
    that one bad number does not void the other answers. `score.py` treats an empty
    field as no answer, so an unanswered question is counted as one unanswered question.
    `reask` asks again for exactly the fields still empty here.

    Three things can leave a question with no answer, and they are not the same:

      declined    the model was asked and would not answer. A result. It gets a row with
                  no values, so every question it was asked is scored as unanswered and
                  counted in the refusal rate.
      unusable    a reply with no answer and no refusal, cut off at `max_tokens` or
                  given as prose instead of a tool call. Not collected, so `resume`
                  retries it. It is not in the panel and is counted.
      no reply    the request never came back: a timeout, a rate limit, a transport
                  error. Also not in the panel, also counted, and also retried.

    Counting either of the last two as a refusal would report the network as a result
    about the models. Counting the first as a collection failure would let a model leave
    the paper's central question by declining it, which is the opposite mistake.

    `data/raw/` is append-only and nothing here edits it. Several records for one prompt
    are merged, the latest valid value for each field winning.
    """
    m = Merged(arm)
    by_key = {q["key"]: q["field"] for q in cfg.questions()}

    # One row per DRAW, not per request. A draw is now several requests, one per
    # question group, and they answer disjoint questions about the same household. The
    # panel the paper is scored from has one row per household, model and draw, so the
    # groups are merged here. Their fields cannot collide, because a field belongs to
    # exactly one group.
    # What the provider says answered, over the first ask and any re-ask. The ids are not
    # dated, so the model behind one could change during a run, and this is what shows it.
    versions: dict[str, set] = {}
    for r in load_responses(arm):
        if r.get("payload") and r.get("model_version"):
            versions.setdefault(f"{r['persona_id']}|{r['model_key']}|{r['draw']}",
                                set()).add(r["model_version"])

    draws: dict[str, dict] = {}
    for pid, r in sorted(m.base.items()):
        got = m.fields.get(pid, {})
        bad = m.why.get(pid, {})
        asked_fields = [by_key[k] for k in r.get("asked", []) if k in by_key]
        missing_asked = [f for f in asked_fields if f not in got]
        reasked = sorted({f for f, n in m.asks.get(pid, {}).items() if n > 1})
        did = f"{r['persona_id']}|{r['model_key']}|{r['draw']}"

        row = draws.get(did)
        if row is None:
            row = draws[did] = {
                "prompt_id": did,
                "persona_id": r["persona_id"],
                "model_key": r["model_key"],
                "model_id": r.get("model_id"),
                "model_version": " ".join(sorted(versions.get(did, ()))),
                "draw": r["draw"],
                "query_date": r.get("query_date"),
                "_got": {},
                "_bad": {},
                "_asked": [],
                "_missing": [],
                "_reasked": set(),
                "_declined": [],
                "_requests": [],
            }
        elif row["model_id"] != r.get("model_id"):
            # Same guard as `Merged._claim`, across groups rather than within one. The
            # paper reports the model id on this row, so two groups answered by two
            # different models cannot become one observation.
            raise RuntimeError(
                f"the requests for draw {did!r} were answered by two different models: "
                f"{row['model_id']!r} and {r.get('model_id')!r}. One row cannot carry "
                f"answers from two models. The raw file is the evidence and is not "
                f"edited, so split the arm instead."
            )

        row["_got"].update(got)
        row["_bad"].update(bad)
        row["_asked"].extend(asked_fields)
        row["_missing"].extend(missing_asked)
        row["_reasked"].update(reasked)
        row["_requests"].append(pid)
        if pid in m.declined:
            row["_declined"].append(r.get("group") or pid)
        if r.get("query_date") and (not row["query_date"]
                                    or r["query_date"] < row["query_date"]):
            row["query_date"] = r["query_date"]

    rows = []
    for did, row in sorted(draws.items()):
        got, bad = row.pop("_got"), row.pop("_bad")
        asked_fields = row.pop("_asked")
        missing_asked = row.pop("_missing")
        reasked = sorted(row.pop("_reasked"))
        declined = row.pop("_declined")
        requests = row.pop("_requests")

        row.update({f: got.get(f) for f in schema.FIELDS})
        row["n_fields"] = len(got)
        row["n_requests"] = len(requests)
        # `parsed` means this draw answered everything it was asked, not every field of the
        # whole schema, because a prompt asks for part of it: a renter is not asked about the mortgage and a
        # group prompt is not asked about the other group.
        row["parsed"] = not missing_asked and bool(asked_fields)
        row["missing_fields"] = " ".join(sorted(bad))
        row["missing_asked"] = " ".join(sorted(set(missing_asked)))
        # The questions that actually reached this draw. A draw is several requests, and
        # a request that errored, timed out or was cut off at `max_tokens` leaves no
        # record, so its fields are absent here. `score.py` reads this and gives those
        # questions no row at all, because a transport failure is not a refusal and must
        # not be scored as one. Without it, one lost windfall request would be counted
        # as a household that declined to say what to do with the money.
        row["asked_fields"] = " ".join(sorted(set(asked_fields)))
        row["reasked_fields"] = " ".join(reasked)
        # True when the model declined at least one of this draw's prompts. The
        # questions in a declined group have no answer and are scored as refusals, and
        # the questions in the other group are unaffected.
        row["declined"] = bool(declined)
        row["declined_groups"] = " ".join(sorted(declined))
        row["parse_error"] = "; ".join(f"{k}: {v}" for k, v in sorted(bad.items())) or None
        rows.append(row)

    df = pd.DataFrame(rows)
    df.attrs["n_no_reply"] = len(m.no_reply)
    df.attrs["n_unusable"] = len(m.unusable)
    df.attrs["n_declined"] = len(m.declined)
    df.attrs["n_reasked"] = int(sum(1 for r in rows if r["reasked_fields"]))
    if write:
        from . import simulate

        cfg.ensure_dirs()
        if df.empty:
            # Nothing is written and the SIMULATED stamp stays, because an empty panel
            # is not evidence. Clearing the stamp here left the figures in outputs/
            # looking like results while still being simulated.
            print("  no usable replies yet, so advice.csv is left as it is")
            _report_losses(m)
            return df

        df.to_csv(cfg.advice_csv(arm), index=False)
        if arm == "main":
            simulate.clear()    # real replies: drop the SIMULATED stamp
        ok = int(df.parsed.sum())
        print(f"  {len(df)} replies, {ok} complete -> {cfg.rel(cfg.advice_csv(arm))}")
        for key, seen in df.groupby("model_key").model_version:
            names = sorted({v for s in seen for v in s.split()})
            print(f"    {key} was answered by {', '.join(names) or 'no version given'}")
            if len(names) > 1:
                print(f"  !! more than one version answered for {key}. The paper reports "
                      f"one, so decide what to do before scoring.")
        n_incomplete = int((df.missing_asked != "").sum())
        if n_incomplete:
            print(f"  {n_incomplete} replies are missing an answer they were asked for.")
            print("  The answers they did give are kept. Ask again for the rest with")
            print(f"  `python -m src reask{'' if arm == 'main' else ' ' + arm}`, which costs "
                  f"only the questions still unanswered.")
        if m.declined:
            print(f"  {len(m.declined)} prompts the model declined. Those are rows in the")
            print("  panel and count towards the refusal rate, not the collection rate.")
        if df.attrs["n_reasked"]:
            print(f"  {df.attrs['n_reasked']} replies were completed by a second ask.")
        _report_losses(m)
    return df


def _report_losses(m: "Merged") -> None:
    """What is not in the panel, and what to run to get it.

    `score` is run on `advice.csv`, so anything missing here is missing from the paper.
    Both of these are collected by rerunning `query`, which resumes.
    """
    if m.unusable:
        reasons = sorted({v for v in m.unusable.values()})
        print(f"  {len(m.unusable)} replies came back with no answer and no refusal "
              f"({', '.join(reasons)}).")
        if "max_tokens" in reasons:
            print("  Raise sampling.max_tokens in settings.yaml first, or the retry will")
            print("  be cut off in the same place.")
        print("  They are not collected, so rerunning `query` asks for them again.")
    if m.no_reply:
        print(f"  {len(m.no_reply)} prompts never came back and are not in the panel.")
        print("  That is a collection rate to report, not a refusal. Rerun `query`")
        print("  to collect them: the run resumes and costs nothing for the rest.")
