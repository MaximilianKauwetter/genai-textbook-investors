"""The stage runner: what `python -m src` does.

    personas -> prompts -> query -> score -> export

`status` reports what exists, what is missing and which assumptions are still
unverified, without running anything.
"""
from __future__ import annotations

import sys
from datetime import datetime

from . import config as cfg

STAGES = ["personas", "prompts", "query", "score", "export"]

ARTIFACTS = {
    "personas": [cfg.PERSONAS_CSV],
    "prompts": [cfg.PROMPTS_JSONL],
    "query": [cfg.responses_jsonl("main")],
    "score": [cfg.BENCHMARK_CSV, cfg.SCORED_CSV],
    "export": [cfg.OUTPUTS / "main_results.csv"],
}


def status() -> None:
    from . import simulate

    s = cfg.settings()
    d = cfg.design()
    models = cfg.active_models()
    n_prompts = d["n_personas"] * max(len(models), 1) * d["draws"]

    print("\nDoes GenAI turn households into textbook investors?")
    print("Household Finance, CBS, Fall 2026\n")
    if cfg.WORK != cfg.ROOT:
        # Otherwise a variable left set in a shell would send paid replies into a
        # sandbox, and every progress line would look as it always does.
        print(f"  !! HF_WORK_ROOT is set. Reading config from {cfg.ROOT}")
        print(f"     and writing everything to {cfg.WORK}\n")
    print(f"  design     {d['n_personas']} personas x {len(models)} models x "
          f"{d['draws']} draws = {n_prompts} prompts")
    print(f"  models     " + (", ".join(f"{m.label} = {m.id}" for m in models) or "none enabled"))
    print(f"  seed       {d['seed']}")
    print(f"  questions  {len(cfg.questions())}")
    print()

    for stage in STAGES:
        files = ARTIFACTS[stage]
        if not files:
            print(f"  {stage:<9} (no artifact, runs on demand)")
            continue
        marks = []
        for f in files:
            if f.exists():
                when = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                marks.append(f"{f.name} {when}")
            else:
                marks.append(f"{f.name} MISSING")
        print(f"  {stage:<9} " + " | ".join(marks))

    print()
    providers = {m.provider for m in models}
    for provider in sorted(providers):
        if provider == "anthropic":
            # Probed, because a client builds without any credential.
            from . import query

            print(f"  key {provider:<10} {query.probe_anthropic()[1]}")
        elif cfg.api_key(provider):
            print(f"  key {provider:<10} set as {cfg.key_name(provider)}, not tested")
        else:
            print(f"  key {provider:<10} NOT SET")

    todo = cfg.unverified()
    if todo:
        print(f"\n  {len(todo)} assumptions still unverified. None of these may appear in")
        print("  the paper as fact until checked against a source:")
        for line in todo:
            print(f"    {line}")

    from . import query

    # A batch that has been paid for and never collected. Every arm, not only the main one.
    for arm in s["arms"]:
        if not cfg.batches_jsonl(arm).exists():
            continue
        for sub in query.pending_batches(arm):
            print(f"\n  !! batch {sub['batch_id']} (arm {arm}) was submitted on "
                  f"{sub['submitted_at']}")
            print(f"     with {sub['n']} requests and was never collected. Results are")
            print("     not kept for ever, so set querying.mode to batch and run `query`.")

    if simulate.is_simulated():
        print("\n  !! the current advice.csv is SIMULATED, not evidence.")
        print("     Run `score` on real replies to replace it.")
    print()


def run_stage(name: str, arm: str = "main") -> None:
    print(f"\n[{name}]" + ("" if arm == "main" else f" arm {arm}"))
    if arm not in cfg.settings()["arms"]:
        raise SystemExit(f"unknown arm {arm!r}")
    if name in ("query", "reask") and not cfg.settings()["arms"][arm].get("enabled"):
        raise SystemExit(f"arm {arm!r} is switched off in settings.yaml, nothing was sent")
    if arm != "main" and name not in ("preflight", "query", "reask"):
        raise SystemExit(f"stage {name!r} works on the main arm only")
    if name == "personas":
        from . import personas

        personas.build()
    elif name == "prompts":
        from . import query

        query.build_prompts()
    elif name == "query":
        from . import query

        query.run(arm)
        # An arm in free text has no answer fields to read. It is labelled by a rule.
        if cfg.settings()["arms"][arm].get("structured_output", True):
            query.to_advice(arm)
        else:
            query.free_text_state(arm)
    elif name == "preflight":
        from . import query

        query.batch_preflight(arm)
    elif name == "reask":
        from . import query

        query.reask(arm)
        query.to_advice(arm)
    elif name == "simulate":
        from . import simulate

        simulate.run()
        from . import score

        score.run()
    elif name == "score":
        from . import score

        score.run()
    elif name == "export":
        from . import analysis

        analysis.export()
    else:
        raise SystemExit(
            f"unknown stage {name!r}. One of: {', '.join(STAGES)}, preflight, reask, "
            f"simulate, status, all"
        )


def main(argv: list[str] | None = None) -> None:
    """Read `action` from settings.yaml, or take it as the first argument.

    A second argument names an arm for `preflight`, `query` and `reask`.

    The argument exists so a stage can be tried without editing the file. A run you mean
    to keep should have its action written in settings.yaml, next to the rest of the
    configuration.
    """
    argv = argv if argv is not None else sys.argv[1:]
    action = argv[0] if argv else cfg.settings()["action"]

    if action == "status":
        status()
    elif action == "all":
        if argv[1:]:
            raise SystemExit("`all` runs the main arm only and takes no second argument")
        for stage in STAGES:
            run_stage(stage)
    else:
        run_stage(action, *argv[1:2])
