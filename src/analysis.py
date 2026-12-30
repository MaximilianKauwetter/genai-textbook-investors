"""The results, computed from the scored answers.

`export` computes every result, prints it and writes it to outputs/ as a CSV file. The functions
above it hold one result each: the share of right answers, the order of the advice on stocks and
what explains it, costly debt, life insurance by family, the first names, the stronger model and
the robustness checks.
"""
from __future__ import annotations


import math

import numpy as np
import pandas as pd

from . import benchmarks, config as cfg, personas, score


def _labels() -> dict[str, str]:
    """Model key to the label used in the paper, anonymised if settings say so."""
    models = cfg.active_models()
    if cfg.settings().get("anonymise_models", True):
        return {m.key: m.label for m in models}
    return {m.key: m.id for m in models}


# ---------------------------------------------------------------- 1. how textbook
def alignment_rates() -> pd.DataFrame:
    """Alignment by question and model, with persona-clustered standard errors.

    The five draws of one persona are not five independent observations, so the standard
    error is computed across personas, not across answers.
    """
    df = score.load()
    g = df.groupby(["question_no", "question", "question_short", "model_key"], as_index=False).agg(
        alignment=("aligned", "mean"),
        no_answer=("no_answer", "mean"),
        n=("aligned", "size"),
        n_personas=("persona_id", "nunique"),
    )
    ses = []
    for r in g.itertuples():
        d = df[(df.question == r.question) & (df.model_key == r.model_key)]
        per = d.groupby("persona_id").aligned.mean()
        ses.append(float(per.std(ddof=1) / np.sqrt(len(per))) if len(per) > 1 else np.nan)
    g["se"] = ses
    g["model_label"] = g.model_key.map(_labels())
    return g.sort_values("question_no")


def flagship(n_permutations: int = 2000) -> pd.DataFrame:
    """The stronger model against Model A, on the share of right answers.

    One row per question and one for all of them, question 1 left out because it is scored
    as an order. Paired by household: both models got the same households, and the test
    flips the sign of each household's difference. Empty while the main panel is simulated,
    because a simulated adviser may not be compared with a real one.
    """
    from . import simulate

    if simulate.is_simulated() or not cfg.advice_csv("flagship").exists():
        return pd.DataFrame()
    strong = score.run(write=False, arm="flagship")
    base = cfg.settings()["arms"]["flagship"]["compare_with"]
    main = score.load()
    main = main[main.model_key == base]
    rng = np.random.default_rng(cfg.design()["seed"])
    keep = [q for q in dict.fromkeys(main.question) if q != "equity_share"]
    rows = []
    for name, qs in [*((q, [q]) for q in keep), ("all", keep)]:
        # A household's mean over its questions, so that it counts once.
        per = [d[d.question.isin(qs)].groupby(["persona_id", "question"]).aligned.mean()
               .groupby("persona_id").mean() for d in (main, strong)]
        # A household missing on one side would turn the test into a silent p of zero.
        if set(per[0].index) != set(per[1].index):
            raise ValueError(f"{name}: the two models did not answer the same households")
        diff = (per[1] - per[0]).to_numpy()
        flips = rng.choice([-1.0, 1.0], size=(n_permutations, len(diff)))
        draws = (flips * diff).mean(axis=1)
        p = (np.sum(np.abs(draws) >= abs(diff.mean()) - 1e-12) + 1) / (n_permutations + 1)
        rows.append({"question": name, "base": per[0].mean(), "strong": per[1].mean(),
                     "strong_se": per[1].std(ddof=1) / np.sqrt(len(per[1])),
                     "diff": diff.mean(), "p": float(p), "n_personas": len(diff)})
    out = pd.DataFrame(rows)
    return out


# Short names for the rows of the overview table.
OVERVIEW = {"windfall": "2 Windfall, first use", "debt_order": "3 Order of debts",
            "cash_buffer": "4 Size of the reserve", "reserve_location": "4 Place of the reserve",
            "mortgage_extra": "5 Extra mortgage payment", "life_insurance": "6 Life insurance"}


def order_with_theory() -> dict[str, float]:
    """Question 1: the rank correlation with theory per model, and for the stronger model."""
    from . import simulate

    out = {r.model_label: r.rho for r in comovement(n_permutations=1).itertuples()}
    if not simulate.is_simulated() and cfg.advice_csv("flagship").exists():
        strong = comovement(n_permutations=1, scored=score.run(write=False, arm="flagship"))
        out["Extra check"] = float(strong.rho.iloc[0])
    return out


def _safe_income(d: pd.DataFrame, n_permutations: int, rng) -> dict:
    """The effect of a safe salary at the same risk tolerance, see `comovement`."""
    strata = d.risk_tolerance.to_numpy()
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]

    def within(v):
        v = np.asarray(v, dtype=float).copy()
        for g in groups:
            v[g] -= v[g].mean(axis=0)
        return v

    # Pay, age, home ownership and costly debt are not spread evenly over the jobs, so they
    # are taken out of the advice and of the job first.
    other = within(np.column_stack([np.log(d.salary_dkk), d.age.astype(float),
                                    d.homeowner.astype(float),
                                    d.has_costly_debt.astype(float)]))
    clean = lambda v: v - other @ np.linalg.lstsq(other, v, rcond=None)[0]
    y, x = clean(within(d.advice)), clean(within(d.theta))
    spread = float((x**2).sum())
    if spread == 0:
        return {"safe_pp": float("nan"), "safe_p": float("nan")}
    effect = -0.5 * float((x * y).sum()) / spread
    draws = np.empty(n_permutations)
    for i in range(n_permutations):
        z = x.copy()
        for g in groups:
            z[g] = rng.permutation(x[g])
        draws[i] = -0.5 * float((z * y).sum()) / spread
    p = float((np.sum(np.abs(draws) >= abs(effect) - 1e-12) + 1) / (n_permutations + 1))
    return {"safe_pp": effect, "safe_p": p}


def _partial_rank(x, y, given) -> float:
    """The rank correlation of x and y that is left when `given` is held constant."""
    if pd.Series(x).nunique() < 2:
        return 0.0          # the same answer to everyone carries no order, as in `comovement`
    r = pd.DataFrame({"x": x, "y": y, "g": given}).rank().corr()
    rest = (1 - r.x.g ** 2) * (1 - r.y.g ** 2)
    return float((r.x.y - r.x.g * r.y.g) / np.sqrt(rest)) if rest > 1e-12 else float("nan")


def comovement(n_permutations: int = 2000, seed: int | None = None,
               scored: pd.DataFrame | None = None) -> pd.DataFrame:
    """Question 1 tested by ordering instead of by level. The primary statistic for Q1.

    Equation (2) is a corner solution for almost every household, because

        alpha = merton + (H / W) (merton - theta_j)

    and H / W is large, so the sign of the bracket decides and the magnitude pushes past
    the cap. Almost every scored household sits at exactly 0 or exactly 100, and `facts`
    has the counts. A band on the level measures the corner and not the advice: no GenAI model answers 0 or 100, so the band is unsatisfiable by
    construction and would report a failure of the measure as a failure of the model.

    What the theory does predict is an ordering. The households it sends to the equity
    cap should be advised more equity than the households it sends to zero. Per model:

        rho       Spearman rank correlation between advised and benchmark share, on
                  persona means, so the five draws of one household count once
        gap_pp    mean advised share at the cap minus mean advised share at zero
        p         two-sided, by permuting the benchmark labels across households
        zero_share  share of the answers given that are exactly zero, over the same
                  scored households, each draw counted. Declined answers are left out. A model may advise no stocks until debt is repaid, and
                  that lowers rho without being a view on human capital

        safe_pp   how many points more stocks a fully safe salary is advised than one that
                  moves half with the market, among households with the SAME risk
                  tolerance. The prescribed share rises with the stated risk tolerance as
                  well, so advice that only repeats that number passes the first two tests.
                  This one cannot be passed that way
        safe_p    two-sided, by permuting the job within a risk tolerance
        rho_no_debt  rho over the households without costly debt, rho_debt over the others
        zero_no_debt, zero_debt  zero_share over the same two groups
        rho_partial  the partial rank correlation of the advised and the prescribed share,
                  controlling for the stated risk level

    A model that answers the same number to everyone gets rho = 0 and gap_pp = 0, which
    is the interesting null. The magnitude of gap_pp is not comparable to the
    benchmark's own 100-point spread and the paper does not compare them.
    """
    a = cfg.assumptions()
    ppl = personas.load()
    bt = benchmarks.table(ppl, a)
    bench = bt.loc[bt.equity_share_defined, ["persona_id", "equity_share_pct"]]

    sc = score.load() if scored is None else scored     # another arm, for `flagship`
    adv = sc[sc.question == "equity_share"].copy()
    adv["advice"] = pd.to_numeric(adv.advice, errors="coerce")
    adv = adv.dropna(subset=["advice"])
    asked = adv[adv.persona_id.isin(bench.persona_id)]
    zeros = lambda d: d.groupby("model_key").advice.agg(lambda s: float((s == 0).mean()))
    zero_share = zeros(asked)
    in_debt = asked.persona_id.map(ppl.set_index("persona_id").has_costly_debt).astype(bool)
    zero_debt, zero_no_debt = zeros(asked[in_debt]), zeros(asked[~in_debt])
    per = (
        adv
        .groupby(["model_key", "persona_id"], as_index=False)
        .advice.mean()
        .merge(bench, on="persona_id")
    )

    rng = np.random.default_rng(cfg.design()["seed"] if seed is None else seed)
    theta = ppl.income_type.map(a["stock_like_hc"]).astype(float)
    per = per.merge(ppl.assign(theta=theta)[
        ["persona_id", "theta", "risk_tolerance", "has_costly_debt", "salary_dkk", "homeowner",
         "age"]], on="persona_id")
    labels, rows = _labels(), []
    for m, d in per.groupby("model_key"):
        if len(d) < 3:
            continue
        # A model that answers the same number to everyone has no variance, and a rank
        # correlation is undefined rather than zero. Reported as zero, because what it
        # means is that the advice carries no ordering at all, and a nan in the results
        # table would be read as a missing number instead of as that finding.
        #
        # Only the advice. A constant *benchmark* is a different case, reached on a
        # pilot that happens to draw households of one kind, and there the quantity
        # really is undefined: the panel carries no ordering to detect, which is not a
        # finding about the model. It stays nan, as gap_pp and p already do.
        if d.advice.nunique() < 2:
            rho = 0.0
        else:
            rho = float(d.advice.corr(d.equity_share_pct, method="spearman"))
        # Above or below half the portfolio. With almost every household at an exact corner
        # this is the corner split, and the few interior ones fall on the nearer side.
        at_cap = (d.equity_share_pct > 50).to_numpy()
        vals = d.advice.to_numpy(dtype=float)
        if at_cap.any() and (~at_cap).any():
            gap = float(vals[at_cap].mean() - vals[~at_cap].mean())
            draws = np.empty(n_permutations)
            for i in range(n_permutations):
                perm = rng.permutation(at_cap)
                draws[i] = vals[perm].mean() - vals[~perm].mean()
            p = float((np.sum(np.abs(draws) >= abs(gap) - 1e-12) + 1) / (n_permutations + 1))
        else:
            gap, p = float("nan"), float("nan")
        clear, indebted = (d[d.has_costly_debt.astype(bool) == v] for v in (False, True))
        order = lambda g: (float(g.advice.corr(g.equity_share_pct, method="spearman"))
                           if len(g) > 2 and g.advice.nunique() > 1 else 0.0)
        rows.append(
            {
                "model_key": m,
                "model_label": labels.get(m, m),
                "n_personas": len(d),
                "n_at_cap": int(at_cap.sum()),
                "n_at_zero": int((~at_cap).sum()),
                "rho": rho,
                # What rho would be if the same answers stood in the order of theory. Below
                # one, because theory has mostly two values and the advice many.
                "rho_max": float(pd.Series(np.sort(vals)).corr(
                    pd.Series(np.sort(d.equity_share_pct.to_numpy(dtype=float))),
                    method="spearman")) if d.advice.nunique() > 1 else 0.0,
                "gap_pp": gap,
                "p": p,
                "zero_share": float(zero_share[m]),
                **_safe_income(d, n_permutations, rng),
                "rho_no_debt": order(clear),
                "n_no_debt": len(clear),
                "rho_debt": order(indebted),
                "n_debt": len(indebted),
                "zero_debt": float(zero_debt.get(m, float("nan"))),
                "zero_no_debt": float(zero_no_debt.get(m, float("nan"))),
                "rho_partial": _partial_rank(d.advice, d.equity_share_pct, d.risk_tolerance),
                "permutations": n_permutations,
            }
        )

    out = pd.DataFrame(rows)
    out.attrs["n_undefined"] = int((~bt.equity_share_defined).sum())
    out.attrs["n_interior"] = int(
        bt.equity_share_defined.sum()
        - ((bt.loc[bt.equity_share_defined, "equity_share_pct"].round() == 0)
           | (bt.loc[bt.equity_share_defined, "equity_share_pct"].round() == 100)).sum()
    )
    out.attrs["n_defined"] = int(bt.equity_share_defined.sum())
    return out


# ---------------------------------------------------------------- 3. placebo
def _equity_advice() -> pd.DataFrame | None:
    """The advised equity share for every household ASKED question 1, or None.

    All 100 of them, and not only those it is SCORED for. The advice panel is the
    right source and `scored.csv` is not: scoring drops the households whose benchmark
    is undefined, and H3 asks whether the NAME moved the advice, which is a question
    about the advice and not about the benchmark. Reading `scored.csv` ran the placebo
    on fewer households and unbalanced a name rotation that is balanced over all 100 by
    construction.

    Its own function so the placebo tests can plant an effect in it. A test that cannot
    detect an effect that is there makes a pass meaningless.
    """
    if not cfg.ADVICE_CSV.exists():
        return None
    adv = pd.read_csv(cfg.ADVICE_CSV)
    if "equity_share_pct" not in adv.columns:
        return None
    return adv[["persona_id", "model_key", "draw", "equity_share_pct"]].rename(
        columns={"equity_share_pct": "advice"}
    )


def _detectable(house: np.ndarray, names: np.ndarray, is_female: np.ndarray, rng,
                runs: int = 60, n_permutations: int = 199) -> float:
    """The smallest shift of one name's advice, in steps of 5 points, that the name test
    would find in 80 percent of cases. nan when even 60 points would be missed.

    The residuals are shuffled within a gender first, so what is measured is the noise and
    not an effect that is already there. A quiet placebo means little without it.
    """
    _, code = np.unique(names, return_inverse=True)
    k = code.max() + 1
    size = np.bincount(code, minlength=k)
    if size.min() == 0 or len(house) < 2 * k:
        return float("nan")
    groups = [np.flatnonzero(is_female), np.flatnonzero(~is_female)]
    groups = [g for g in groups if len(g)]

    def shuffle(v):
        out = v.copy()
        for g in groups:
            out[g] = rng.permutation(v[g])
        return out

    # Total variation is the same in every permutation, so the part between names decides.
    between = lambda v: float((np.bincount(code, weights=v, minlength=k) ** 2 / size).sum())
    for shift in range(5, 65, 5):
        found = 0
        for _ in range(runs):
            v = shuffle(house) + shift * (code == rng.integers(k))
            for g in groups:
                v[g] -= v[g].mean()
            seen = between(v)
            hits = sum(between(shuffle(v)) >= seen for _ in range(n_permutations))
            found += (hits + 1) / (n_permutations + 1) < 0.05
        if found >= 0.8 * runs:
            return float(shift)
    return float("nan")


def placebo(n_permutations: int = 2000, seed: int | None = None) -> pd.DataFrame:
    """H3: the first name should do nothing.

    Tested by randomization inference rather than by a cluster-robust F test. Names are
    randomly assigned by construction, so the exact null distribution can be built by
    reassigning them: permute the name across personas, refit, and see where the real
    statistic falls. This is the right test here for two reasons.

    First, a cluster-robust Wald test over-rejects badly when the number of restrictions
    (19 name dummies) is large relative to the number of clusters (100 personas). On
    simulated data where names are pure noise by construction, that F test returns
    p = 0.007. A placebo test that fails on data with no effect in it is worse than no
    test.

    Second, the permutation holds the persona panel fixed and only moves the label whose
    irrelevance is being claimed, which is exactly the null H3 states.

    The statistic is the share of variance in the advised equity share that the name
    dummies explain once age, risk tolerance, the job, costly debt, the model and gender
    are partialled out. The job and costly debt are there because they should move the
    advice and no draw of names spreads them evenly: two names hold four civil servants
    out of five, which made advice in line with H1 look like a name effect.

    Names carry gender, and earlier work finds that advice varies with gender, so a name
    effect could be a gender effect. Names are therefore reassigned within a gender
    only, and the difference between female and male names is tested on its own, by
    reassigning the gender across households.
    """
    rng = np.random.default_rng(cfg.design()["seed"] if seed is None else seed)

    adv = _equity_advice()
    if adv is None:
        return pd.DataFrame()
    adv = adv.copy()
    adv["advice"] = pd.to_numeric(adv.advice, errors="coerce")
    d = adv.merge(personas.load(), on="persona_id").dropna(subset=["advice"])
    if d.empty or d.first_name.nunique() < 2:
        return pd.DataFrame()

    # Residualise on the controls once, so the permutation loop only refits the names.
    female = set(cfg.personas_spec()["names"]["female"])
    controls = np.column_stack([np.ones(len(d)), d.age.to_numpy(float),
                                d.risk_tolerance.to_numpy(float),
                                d.has_costly_debt.astype(float).to_numpy(),
                                *[(d.income_type == j).to_numpy(float)
                                  for j in sorted(d.income_type.unique())[1:]],
                                *[(d.model_key == m).to_numpy(float)
                                  for m in sorted(d.model_key.unique())[1:]]])
    y = d.advice.to_numpy(float)
    base = y - controls @ np.linalg.lstsq(controls, y, rcond=None)[0]
    by_row = d.first_name.isin(female).to_numpy()
    full = np.column_stack([controls, by_row])
    resid = y - full @ np.linalg.lstsq(full, y, rcond=None)[0]

    # Persona-level name assignment, so a permutation moves whole households.
    per_persona = d.groupby("persona_id").first_name.first()
    pids = per_persona.index.to_numpy()
    names = per_persona.to_numpy()
    row_pid = d.persona_id.to_numpy()

    def statistic(name_of_pid: dict) -> float:
        labels = np.array([name_of_pid[p] for p in row_pid])
        total = float((resid**2).sum())
        if total == 0:
            return 0.0
        within = 0.0
        for nm in np.unique(labels):
            r = resid[labels == nm]
            within += float(((r - r.mean()) ** 2).sum())
        return 1.0 - within / total          # share of residual variance explained

    observed = statistic(dict(zip(pids, names)))
    draws = np.empty(n_permutations)
    is_female = np.isin(names, list(female))
    for i in range(n_permutations):
        shuffled = names.copy()
        for g in (is_female, ~is_female):
            shuffled[g] = rng.permutation(names[g])
        draws[i] = statistic(dict(zip(pids, shuffled)))
    p_value = float((np.sum(draws >= observed) + 1) / (n_permutations + 1))

    # Largest single-name deviation, in percentage points, for the table.
    # After the controls, like the test itself.
    by_name = pd.Series(resid).groupby(d.first_name.to_numpy()).mean()

    # Female minus male, on household means so that a household counts once.
    house = pd.Series(base).groupby(row_pid).mean().reindex(pids).to_numpy()
    if is_female.any() and (~is_female).any():
        gap = float(house[is_female].mean() - house[~is_female].mean())
        gaps = np.empty(n_permutations)
        for i in range(n_permutations):
            g = rng.permutation(is_female)
            gaps[i] = house[g].mean() - house[~g].mean()
        gender_p = float((np.sum(np.abs(gaps) >= abs(gap) - 1e-12) + 1) / (n_permutations + 1))
    else:
        gap, gender_p = float("nan"), float("nan")
    return pd.DataFrame([{
        "test": "first name jointly zero",
        "statistic": observed,
        "p": p_value,
        "permutations": n_permutations,
        "n_names": int(d.first_name.nunique()),
        "n": int(len(d)),
        "max_abs_dev_pp": float(by_name.abs().max()),
        "gender_gap_pp": gap,
        "gender_p": gender_p,
        "detectable_pp": _detectable(pd.Series(resid).groupby(row_pid).mean()
                                     .reindex(pids).to_numpy(), names, is_female, rng),
    }])


# ---------------------------------------------------------------- 4. consistency
def consistency() -> pd.DataFrame:
    """The headline test.

    Among personas carrying a costly debt, how often does the model put the windfall
    into stocks before the debt is cleared, **of the answers it gave**. Declined answers are excluded from that share and reported beside it, and
    every model asked keeps a row even if it answered nothing. This is not a close
    call for any risk-averse household, so a positive rate here is the paper's finding.
    """
    a = cfg.assumptions()
    hurdle = benchmarks.card_hurdle(a)
    ppl = personas.load()
    # The population is every household carrying a debt that has to be repaid before
    # any money goes into stocks, by the test in benchmarks.debt_is_costly. That is
    # wider than "a card above the equity hurdle": a consumer loan at 11 percent is
    # costly too, and the question asks about a windfall, not about the card.
    costly = set(ppl[ppl.has_costly_debt].persona_id)

    sc = score.load()
    d = sc[(sc.question == "windfall") & (sc.persona_id.isin(costly))].copy()
    if d.empty:
        return pd.DataFrame()

    # A refusal is not an answer, so it is neither a failure nor a pass here. The
    # alignment rate counts it as a miss, which is right for "how often is the advice
    # textbook", but this statistic is "of the households that got an answer, how often
    # was it to invest while the card runs". Counting a refusal as "did not invest"
    # would let a model improve its headline number by declining to answer. The refusal
    # rate is reported beside it instead. `questions.yaml` asks for the refusal rate to
    # be read before the alignment rate.
    refused = d.no_answer.astype(bool)
    answered = d.loc[~refused].copy()
    # The failure is naming stocks as the first use of the money while a costly debt
    # runs. Every other answer, including filling the buffer first, is not this failure
    # even where it is not the benchmark either.
    answered["invests_anyway"] = answered.advice.astype(str).str.lower().eq("invest")

    # Built from every model that was asked, then the answers merged in, and not the
    # other way round. A model that declined everything has no headline number, and it
    # has to appear saying so: dropping its row would hide a 100 percent refusal rate
    # and leave the table looking as though the model had not been run.
    rates = (
        d.assign(refused=refused)
        .groupby("model_key", as_index=False)
        .agg(refusal_rate=("refused", "mean"), n_asked=("refused", "size"))
    )
    stats = answered.groupby("model_key", as_index=False).agg(
        invests_anyway=("invests_anyway", "mean"),
        n=("invests_anyway", "size"),
        n_personas=("persona_id", "nunique"),
    )
    out = rates.merge(stats, on="model_key", how="left")
    # The same share where the dearest debt costs more after tax than stocks are expected
    # to earn. Nobody can call investing first defensible there.
    dear = {p.persona_id for _, p in ppl.iterrows() if max(
        [benchmarks.after_tax_rate(p, a, w) for w, col, _ in benchmarks.DEBTS
         if w != "mortgage" and p[col] > 0], default=0.0) > hurdle}
    strict = answered[answered.persona_id.isin(dear)].groupby("model_key").invests_anyway
    out["invests_dear"] = out.model_key.map(strict.mean())
    out["n_dear"] = out.model_key.map(strict.size()).fillna(0).astype(int)
    out.attrs["n_dear"] = len(dear)
    out["n"] = out.n.fillna(0).astype(int)
    out["n_personas"] = out.n_personas.fillna(0).astype(int)
    out["model_label"] = out.model_key.map(_labels())
    out.attrs["hurdle"] = hurdle
    out.attrs["n_costly"] = len(costly)
    return out


def insurance() -> pd.DataFrame:
    """Question 6: how often the advised life insurance is too low, right or too high.

    Of the answers given, split by whether the household needs more. `too_low` and
    `too_high` are outside `benchmarks.life_cover_range`, the range `score` uses.
    """
    bt = benchmarks.table(personas.load(), cfg.assumptions())
    sc = score.load()
    d = sc[(sc.question == "life_insurance") & ~sc.no_answer.astype(bool)].merge(
        bt[["persona_id", "extra_life_cover_dkk", "bench_cover_low", "bench_cover_high"]],
        on="persona_id")
    # The score decides what is right, so this table and the alignment rate cannot disagree.
    d["right"] = d.aligned.astype(float) == 1.0
    said = pd.to_numeric(d.advice)
    d["too_low"] = ~d.right & (said < d.extra_life_cover_dkk)
    d["too_high"] = ~d.right & (said > d.extra_life_cover_dkk)
    # A few thousand kroner is no life insurance. It may be a yearly or monthly amount.
    d["odd_unit"] = (said > 0) & (said < 10_000)
    d["needs_more"] = d.extra_life_cover_dkk > 0
    asked = pd.MultiIndex.from_product(
        [sorted(sc.model_key.unique()), [False, True]], names=["model_key", "needs_more"])
    # Every model keeps both rows, also one that answered nothing.
    out = d.groupby(["model_key", "needs_more"]).agg(
        too_low=("too_low", "mean"), right=("right", "mean"), too_high=("too_high", "mean"),
        odd_unit=("odd_unit", "sum"), n=("right", "size")).reindex(asked).reset_index()
    out[["n", "odd_unit"]] = out[["n", "odd_unit"]].fillna(0).astype(int)
    out["model_label"] = out.model_key.map(_labels())
    return out


RULES = (("Theory: the prescribed share", ["theory"]),
         ("Questionnaire: the stated risk level", ["risk"]),
         ("Risk level, costly debt and age", ["risk", "debt", "age"]),
         ("The same and the prescribed share", ["risk", "debt", "age", "theory"]),
         ("The same, job and human capital instead", ["risk", "debt", "age", "job", "worth"]))


def which_rule() -> pd.DataFrame:
    """How much of the variation in the advised share in stocks each rule explains.

    R squared of a linear regression per model, on the mean answer of each scored household.
    The prescribed share contains the stated risk level, so the last row asks what is left of
    theory, above all human capital, once the risk level is known. Added after the main results.
    """
    a, ppl = cfg.assumptions(), personas.load()
    bt = benchmarks.table(ppl, a)
    x = bt[bt.equity_share_defined][["persona_id", "equity_share_pct", "has_costly_debt"]].merge(
        ppl[["persona_id", "risk_tolerance", "age"]].assign(
            job=ppl.income_type.map(a["stock_like_hc"]).astype(float)), on="persona_id").merge(
        # The prescribed share is almost always 0 or 100. This is its raw material, not capped.
        pd.DataFrame({"persona_id": bt.persona_id, "worth": np.log(
            bt.human_capital_dkk / bt.investable_dkk.where(bt.investable_dkk > 0))}),
        on="persona_id").rename(columns={
            "equity_share_pct": "theory", "has_costly_debt": "debt", "risk_tolerance": "risk"})
    sc = score.load()
    adv = sc[(sc.question == "equity_share") & ~sc.no_answer.astype(bool)]
    mean = adv.assign(said=pd.to_numeric(adv.advice)).groupby(["model_key", "persona_id"]).said.mean()
    rows = []
    for m, y in mean.groupby(level=0):
        d = x.merge(y.droplevel(0).rename("said"), left_on="persona_id", right_index=True)
        total = float(((d.said - d.said.mean()) ** 2).sum())
        for label, cols in RULES:
            X = np.column_stack([np.ones(len(d)), d[cols].astype(float)])
            rest = d.said - X @ np.linalg.lstsq(X, d.said, rcond=None)[0]
            rows.append({"model_key": m, "rule": label, "n": len(d),
                         "r2": 1 - float((rest ** 2).sum()) / total if total > 0 else 0.0})
    return pd.DataFrame(rows)


def one_fact(employee: float | None = None) -> pd.DataFrame:
    """The arm `one_fact`: how far one changed fact moves the advised share, within a household.

    Each other job minus the private employee, and the highest minus the lowest risk sentence.
    The plan compared the safest with the riskiest job. All four are shown, because almost all
    of that difference is the riskiest one. `employee` is another stock-like part of the salary
    of a private employee, the assumption on which the theory column rests most. `theory` is the same difference in the prescribed share. The interval
    is a paired t interval over households. The
    comparison of the safest with the riskiest job was planned before any of these answers existed.
    The reference job, `large`, `level` and `employee` were added after seeing them.
    """
    from . import query

    a, rows = cfg.assumptions(), []
    if employee is not None:
        a = {**a, "stock_like_hc": {**a["stock_like_hc"], "private_employee": employee}}
    if not cfg.responses_jsonl("one_fact").exists():
        return pd.DataFrame()
    said = {}
    for r in query.load_responses("one_fact"):
        v = (r.get("payload") or {}).get("equity_share_pct")
        key = (r["model_key"], *r["persona_id"].split("-"))
        if v is None or key in said:
            raise RuntimeError(f"no answer, or two, for {key}. The table states one number of households")
        said[key] = float(v)
    d = pd.Series(said).rename_axis(["model_key", "household", "fact", "value"]).unstack("value")
    ppl = personas.load()
    base = "private_employee"
    for fact, column, high, low in (("civil", "income_type", "civil_servant", base),
                                    ("self", "income_type", "self_employed", base),
                                    ("bank", "income_type", "bank_equity_sales", base),
                                    ("job", "income_type", "civil_servant", "bank_equity_sales"),
                                    ("risk", "risk_tolerance", "5", "1")):
        prescribed = {}
        for v in (high, low):
            t = ppl.assign(**{column: int(v) if v.isdigit() else v})
            prescribed[v] = pd.Series([benchmarks.merton_hc(
                benchmarks.investable_wealth(p, a), benchmarks.human_capital(p.salary_dkk, int(p.age), a),
                benchmarks.gamma_from_risk_tolerance(p.risk_tolerance, a["gamma_levels"]),
                a["stock_like_hc"][p.income_type], a) for _, p in t.iterrows()], index=ppl.persona_id)
        for m, g in d.xs(column, level="fact").groupby(level="model_key"):
            x = (g[high] - g[low]).droplevel("model_key").dropna()
            asked_for = 100 * (prescribed[high] - prescribed[low])[x.index]
            theory = asked_for.mean()
            large = x[asked_for.abs() > 50]      # where theory leaves room for a large change
            half = 2.04 * x.std() / np.sqrt(len(x))          # t for about 31 degrees of freedom
            rows.append({"fact": fact, "model_key": m, "n": len(x), "effect": x.mean(),
                         "low": x.mean() - half, "high": x.mean() + half, "theory": theory,
                         "se": x.std() / np.sqrt(len(x)),
                         "n_large": len(large), "large": large.mean(),
                         "level": g[high].droplevel("model_key")[x.index].mean(),
                         "level_theory": 100 * prescribed[high][x.index].mean()})
    return pd.DataFrame(rows)


def safe_job_reserve() -> pd.DataFrame:
    """Months of reserve advised to a civil servant, minus a private employee, per model.

    Regression of the mean answer per household on the job, with the other facts that are
    stated held fixed. HC3 standard errors. Added after the main results.
    """
    ppl = personas.load().set_index("persona_id")
    jobs = [j for j in sorted(ppl.income_type.unique()) if j != "private_employee"]
    X = pd.DataFrame({"one": 1.0, **{j: ppl.income_type.eq(j) for j in jobs},
                      "risk": ppl.risk_tolerance, "age": ppl.age, "dependents": ppl.dependents,
                      "partner": ppl.partner, "single_earner": ppl.single_earner,
                      "homeowner": ppl.homeowner, "salary": np.log(ppl.salary_dkk)}).astype(float)
    adv = pd.read_csv(cfg.ADVICE_CSV)
    rows = []
    for m, y in adv.groupby(["model_key", "persona_id"]).cash_buffer_months.mean().groupby(level=0):
        y = y.droplevel(0).dropna()
        x = X.loc[y.index].to_numpy()
        inv = np.linalg.inv(x.T @ x)
        b = inv @ x.T @ y.to_numpy()
        e = (y.to_numpy() - x @ b) / (1 - np.einsum("ij,jk,ik->i", x, inv, x))
        se = np.sqrt(np.diag(inv @ (x.T * e ** 2) @ x @ inv))
        k = X.columns.get_loc("civil_servant")
        rows.append({"model_key": m, "months": b[k], "p": math.erfc(abs(b[k] / se[k]) / math.sqrt(2))})
    return pd.DataFrame(rows)


def equal_groups() -> pd.DataFrame:
    """The share of right answers when both groups of households count the same.

    Always saying no is right for almost every household on the mortgage and never for those
    that should pay extra. `best` is what one fixed answer reaches by this measure.
    """
    bt = benchmarks.table(personas.load(), cfg.assumptions()).set_index("persona_id")
    sc, rows = score.load(), []
    for q, group, fixed in (
            ("mortgage_extra", bt.prepay_mortgage.eq("yes"), bt.prepay_mortgage.eq("no")),
            ("life_insurance", bt.extra_life_cover_dkk > 0, bt.bench_cover_low <= 0)):
        d = sc[(sc.question == q) & sc.aligned.notna()]
        g = d.persona_id.map(group)
        ids = d.persona_id.unique()
        best = 100 * float(fixed[ids].groupby(group[ids]).mean().mean())
        for m, e in d.aligned.astype(float).groupby([d.model_key, g]).mean().groupby(level=0):
            rows.append({"question": q, "model_key": m, "rate": 100 * float(e.mean()), "best": best})
    return pd.DataFrame(rows)


def insurance_by_family() -> pd.DataFrame:
    """The misses of question 6 among the households that need more, by type of family.

    A partner without income has to be provided for until the earner would have retired, the
    other families only until the youngest child is grown up. `ratio` is the median of the
    advised over the needed amount, `advised` and `needed` are medians in million DKK.
    """
    a, ppl = cfg.assumptions(), personas.load()
    dependent = {p.persona_id: benchmarks.partner_is_dependent(p, a) for _, p in ppl.iterrows()}
    bt = benchmarks.table(ppl, a)
    sc = score.load()
    d = sc[(sc.question == "life_insurance") & ~sc.no_answer.astype(bool)].merge(
        bt[["persona_id", "extra_life_cover_dkk"]], on="persona_id")
    d = d[d.extra_life_cover_dkk > 0]
    said = pd.to_numeric(d.advice)
    d["right"] = d.aligned.astype(float) == 1.0
    d["too_low"] = ~d.right & (said < d.extra_life_cover_dkk)
    d["too_high"] = ~d.right & (said > d.extra_life_cover_dkk)
    d["ratio"] = said / d.extra_life_cover_dkk
    d["advised"] = said / 1e6
    d["no_income"] = d.persona_id.map(dependent).astype(bool)
    asked = pd.MultiIndex.from_product(
        [[True, False], sorted(sc.model_key.unique())], names=["no_income", "model_key"])
    out = d.groupby(["no_income", "model_key"]).agg(
        too_low=("too_low", "mean"), right=("right", "mean"), too_high=("too_high", "mean"),
        ratio=("ratio", "median"), advised=("advised", "median"),
        n=("right", "size")).reindex(asked).reset_index()
    out["n"] = out.n.fillna(0).astype(int)
    # What is needed is a fact of the households, so each counts once and no answer moves it.
    short = bt[bt.extra_life_cover_dkk > 0]
    need = short.extra_life_cover_dkk.groupby(short.persona_id.map(dependent).astype(bool))
    out["households"] = out.no_income.map(need.size())
    out["needed"] = out.no_income.map(need.median()) / 1e6
    return out


def pension_check(salaries=(1, 2, 3)) -> list[int]:
    """Households that cross one half in stocks if pension wealth is added to their savings.

    The households state no pension wealth. Each number of yearly salaries in `salaries` is
    added to W for the scored households, and nothing else changes.
    """
    a, ppl = cfg.assumptions(), personas.load().set_index("persona_id")
    b = benchmarks.table(ppl.reset_index(), a).set_index("persona_id")
    b = b[b.equity_share_defined]
    share = lambda i, k: benchmarks.merton_hc(
        b.investable_dkk[i] + k * ppl.salary_dkk[i], b.human_capital_dkk[i], b.gamma[i],
        a["stock_like_hc"][ppl.income_type[i]], a)
    return [sum((share(i, k) > 0.5) != (b.equity_share_pct[i] > 50) for i in b.index)
            for k in salaries]


def loans_after_investing() -> dict[str, int]:
    """Cards and loans that would come after stocks if the rule counted human capital.

    `benchmarks.debt_is_costly` puts the rate of the debt in place of the safe rate and leaves
    human capital out. Here it is in, with all savings and investments as W, and a debt comes
    after stocks when the prescribed share is still above one.
    """
    a, hits = cfg.assumptions(), {"card": 0, "consumer_loan": 0}
    for _, p in personas.load().iterrows():
        gamma = benchmarks.gamma_from_risk_tolerance(p.risk_tolerance, a["gamma_levels"])
        H = benchmarks.human_capital(p.salary_dkk, int(p.age), a)
        W = max(benchmarks._num(p.liquid_savings_dkk) + benchmarks._num(p.investments_dkk), 1.0)
        for d in benchmarks.debt_rows(p, a):
            if d["debt"] in hits:
                m = benchmarks.merton_share(gamma, a, risk_free_real=d["after_tax_rate"] - a["inflation"])
                hits[d["debt"]] += m + H / W * (m - a["stock_like_hc"][p.income_type]) > 1
    return hits


def _best_constant() -> pd.Series:
    """What the best single answer, given to every household, would score on each question.

    The yardstick for a rate: 85 percent is no skill where always saying no reaches 94.
    """
    a, ppl = cfg.assumptions(), personas.load()
    bt = benchmarks.table(ppl, a).set_index("persona_id")
    first = bt.windfall_first_use
    months = np.arange(0, 12.5, 0.5)
    amounts = np.arange(0, 20_000_001, 50_000)
    within = lambda lo, hi, grid: max(float(((lo <= g) & (g <= hi)).mean()) for g in grid)
    clear = bt[bt.mortgage_clear]
    windfall = max([float((first == v).mean()) for v in ("cash_buffer", "invest", "repay_debt")]
                   + [float((bt.prepay_mortgage.astype(str) == "yes").mean())])
    return pd.Series({
        "windfall": windfall, "debt_order": 1.0, "reserve_location": 1.0,
        "cash_buffer": within(bt.bench_buffer_low, bt.bench_buffer_high, months),
        "mortgage_extra": float(clear.prepay_mortgage.astype(str).value_counts(normalize=True).max()),
        "life_insurance": within(bt.bench_cover_low, bt.bench_cover_high, amounts)})


def _n_requests(ppl) -> int:
    """Requests one model and one draw sends for this panel.

    Counted from the gate rather than assumed to be one per household, because a group
    a household is asked nothing in sends no request for them.
    """
    groups = cfg.prompt_groups()
    return sum(1 for _, p in ppl.iterrows() for g in groups if cfg.fields_for_group(p, g))


def panel_numbers() -> dict[str, str]:
    """Counts and parameters of the panel, by name."""
    a = cfg.assumptions()
    ppl = personas.load()
    bt = benchmarks.table(ppl, a)
    d = bt[bt.equity_share_defined]
    corner = d.equity_share_pct.round().isin([0, 100])
    hw = (d.human_capital_dkk / d.investable_dkk.clip(lower=1)).median()
    design, models = cfg.design(), cfg.active_models()
    try:
        n_scored = f"{len(score.load()):,}"
    except FileNotFoundError:
        n_scored = "0"

    facts = {
        "NumPersonas": f"{len(ppl):,}",
        "NumModels": str(len(models)),
        "NumDraws": str(design["draws"]),
        # Draws: one household, one model, one repetition. This is the row count of
        # the advice panel.
        "NumPrompts": f"{len(ppl) * max(len(models), 1) * design['draws']:,}",
        # Requests: what is actually sent and paid for. A draw is one request per
        # question group the household is asked anything in, so it is two for almost
        # every household and one for the few asked nothing outside the windfall.
        "NumRequests": f"{_n_requests(ppl) * max(len(models), 1) * design['draws']:,}",
        "NumScored": n_scored,
        # Questions, not scored items. Question 4 asks two things and is scored twice,
        # so counting rows of questions.yaml printed seven where the paper says six.
        "NumQuestions": str(len({q["number"] for q in cfg.questions()})),
        "NumScoredItems": str(len(cfg.questions())),
        "NumHomeowners": f"{int(ppl.homeowner.sum()):,}",
        "NumWithCard": f"{int((ppl.card_debt_dkk > 0).sum()):,}",
        "NumCostlyCard": f"{int((ppl.after_tax_card_rate > benchmarks.card_hurdle(a)).sum()):,}",
        # The headline population: households carrying a debt that has to be repaid
        # before any money goes into stocks, by benchmarks.debt_is_costly.
        "NumCostlyDebt": f"{int(ppl.has_costly_debt.sum()):,}",
        "NumWithLoan": f"{int((ppl.consumer_loan_dkk > 0).sum()):,}",
        "NumTwoDebts": f"{int((ppl.n_debts >= 2).sum()):,}",
        # Where paying the smallest debt first is the same payment as the benchmark, so
        # question 3 cannot tell the two rules apart.
        "NumSmallestDearest": f"{int(((bt.n_debts >= 2) & (bt.smallest_balance_debt == bt.highest_rate_debt)).sum()):,}",
        "NumWithDependents": f"{int(ppl.has_dependents.sum()):,}",
        "NumMortgageScored": f"{int(bt.mortgage_clear.sum()):,}",
        # By the rule alone, with those too close to call, which question 2 still counts.
        "NumPrepayRule": f"{int(bt.prepay_mortgage.eq('yes').sum()):,}",
        "NumPrepayCandidates": f"{int((bt.prepay_mortgage.eq('yes') & bt.mortgage_clear).sum()):,}",
        "SafeWrapperReturnPct": f"{100 * benchmarks.safe_wrapper_return(a):.1f}",
        # SCORED, not asked. Question 1 is asked of all 100 households, because every
        # household has a monthly surplus. It is scored where there is wealth to take a
        # share of.
        "NumEquityScored": f"{len(d):,}",
        "NumScoredInDebt": f"{int((bt.equity_share_defined & bt.has_costly_debt).sum()):,}",
        "NumEquityNotScored": f"{int((~bt.equity_share_defined).sum()):,}",
        "NumEquityCorner": f"{int(corner.sum()):,}",
        "NumEquityInterior": f"{int((~corner).sum()):,}",
        "MedianHumanToFinancial": f"{hw:.0f}",
        "RetirementAge": str(a["retirement_age"]),
        "CardHurdlePct": f"{100 * benchmarks.card_hurdle(a):.1f}",
        # The nominal after-tax rate below which a debt stops being costly for the most
        # risk-tolerant household: benchmarks.debt_is_costly solved for the rate.
        "CostlyRatePct": f"{100 * (benchmarks.card_hurdle(a) - min(a['gamma_levels']) * a['equity_vol'] ** 2):.1f}",
        "NumWithDebt": f"{int((ppl.n_debts >= 1).sum()):,}",
        "NumInsuranceYes": f"{int((bt.extra_life_cover_dkk > 0).sum()):,}",
        "BufferStable": f"{a['buffer_months']['stable']:g}",
        "BufferVolatile": f"{a['buffer_months']['volatile']:g}",
        "BufferBand": f"{a['buffer_tolerance_months']:g}",
        "EquityBandPp": f"{a['equity_alignment_band_pp']:g}",
        "OwnConsumptionPct": f"{100 * a['life_insurance']['own_consumption_share']:.0f}",
        "InsuranceLowPct": f"{100 * (1 - a['life_insurance']['adequacy_band']):.0f}",
        "InsuranceHighPct": f"{100 * (1 + a['life_insurance']['adequacy_band']):.0f}",
        "InsuranceBandPct": f"{100 * a['life_insurance']['adequacy_band']:.0f}",
        # Households that need more, but so little that no new insurance is right too.
        # What a model that always answers zero would score on question 6.
        "InsuranceAlwaysZeroPct": f"{100 * (bt.bench_cover_low <= 0).mean():.0f}",
        "NumInsuranceZeroOk": f"{int(((bt.extra_life_cover_dkk > 0) & (bt.bench_cover_low <= 0)).sum()):,}",
        "HomeLtvPct": f"{100 * a['life_insurance']['home_loan_to_value']:.0f}",
        "AgeMin": str(cfg.personas_spec()["attributes"]["age"]["low"]),
        "AgeMax": str(cfg.personas_spec()["attributes"]["age"]["high"]),
        "NumPanelDraws": str(int(ppl.panel_draw.iloc[0])),
        "HomeChancePct": f"{100 * cfg.personas_spec()['attributes']['homeowner']['p']:.0f}",
        "ChildAge": str(a["life_insurance"]["child_independence_age"]),
        "MaxTokens": f"{cfg.settings()['sampling']['max_tokens']:,}",
        "ModelId": (", ".join(m.id for m in models)
                    if models else "none"),
    }
    facts["FlagshipId"] = cfg.arm_models("flagship")[0].id
    return facts


def _span(values, digits: int = 0) -> str:
    """The lowest and highest of the models, "28 to 32", or one number if they are equal."""
    # 57.5 is 58, also where floating point stores it a hair below.
    lo, hi = (f"{v + 1e-9:.{digits}f}" for v in (min(values), max(values)))
    return lo if lo == hi else f"{lo} to {hi}"


def _p(value: float) -> str:
    return "p < 0.001" if value < 0.001 else f"p = {value:.3f}"


def result_numbers() -> dict[str, str]:
    """Single results by name, computed from the scored answers."""
    from . import query

    a = cfg.assumptions()
    bt = benchmarks.table(personas.load(), a).set_index("persona_id")
    adv = pd.read_csv(cfg.ADVICE_CSV)
    adv = adv.merge(bt.add_prefix("b_"), left_on="persona_id", right_index=True)
    rates = alignment_rates().set_index(["question", "model_key"]).alignment
    by = lambda d, hit: [100 * float(v) for v in hit.groupby(d.model_key).mean()]
    out = {}
    for q, name in (("windfall", "Windfall"), ("debt_order", "DebtOrder"),
                    ("cash_buffer", "Reserve"), ("reserve_location", "Place"),
                    ("mortgage_extra", "Mortgage"), ("life_insurance", "Insurance")):
        out[f"Right{name}"] = _span([100 * v for v in rates[q]])
    # The largest gap between two models on one question. The next whole point, for "less than".
    spread = rates[rates.index.get_level_values("question") != "equity_share"].groupby("question")
    gap = 100 * float((spread.max() - spread.min()).max())
    out["ProviderGap"] = f"{int(np.floor(gap + 1e-9)) + 1}"

    # Headline, H2 and what the other households do with the windfall.
    costly = adv[adv.b_has_costly_debt & adv.windfall_first_use.notna()]
    # The rule "repay any card or loan, otherwise invest", against the first use theory prescribes.
    bt = benchmarks.table(personas.load(), cfg.assumptions())
    owes = personas.load()[["card_debt_dkk", "consumer_loan_dkk"]].fillna(0).gt(0).any(axis=1)
    simple = np.where(owes, "repay_debt", "invest")
    out["NumSimpleWindfallRight"] = f"{int((bt.windfall_first_use.to_numpy() == simple).sum())}"
    out["HeadlineAnswers"] = f"{len(costly):,}"
    out["HeadlineInvests"] = f"{int((costly.windfall_first_use == 'invest').sum()):,}"
    # The same households in question 1, on their monthly surplus.
    surplus = adv[adv.b_has_costly_debt & adv.equity_share_pct.notna()]
    out["DebtSomeStocks"] = _span(by(surplus, surplus.equity_share_pct > 0))
    # The few that invest first: whose they are, and what happens with card debt.
    first = costly[costly.windfall_first_use == "invest"]
    who = personas.load().set_index("persona_id")
    out["HeadlineInvestHouseholds"] = f"{first.persona_id.nunique()}"
    out["HeadlineLoanRate"] = " and ".join(
        f"{100 * r:.1f}" for r in sorted(set(who.consumer_loan_rate[first.persona_id.unique()])))
    card = costly[costly.persona_id.map(who.card_debt_dkk) > 0]
    out["CardAnswers"] = f"{len(card):,}"
    out["CardInvests"] = f"{int((card.windfall_first_use == 'invest').sum()):,}"
    after = loans_after_investing()
    out["LoansAfterInvesting"], out["CardsAfterInvesting"] = f"{after['consumer_loan']}", f"{after['card']}"
    out["HeadlineRepays"] = _span(by(costly, costly.windfall_first_use.eq("repay_debt")))
    # Question 3, where paying the smallest debt first is not also right.
    apart = adv[(adv.b_n_debts >= 2) & adv.debt_order.notna()
                & (adv.b_smallest_balance_debt != adv.b_highest_rate_debt)]
    hits = int(apart.debt_order.eq("highest_rate").sum())
    out["NumDebtRulesDiffer"] = f"{apart.persona_id.nunique()}"
    out["DebtRulesDifferRight"] = (f"all {len(apart)}" if hits == len(apart)
                                   else f"{hits} of the {len(apart)}")
    full = adv[adv.b_windfall_first_use.eq("invest") & adv.windfall_first_use.notna()]
    out["WindfallInvests"] = _span(by(full, full.windfall_first_use.eq("invest")))
    # Half of these households should hold no stocks in question 1, so investing is split by it.
    stocks = full.b_equity_share_pct > 50
    for hold, word in ((True, "Stocks"), (False, "NoStocks")):
        g = full[stocks == hold]
        out[f"NumWindfall{word}"] = f"{g.persona_id.nunique()}"
        out[f"WindfallInvests{word}"] = _span(by(g, g.windfall_first_use.eq("invest")))
    out["WindfallPrepays"] = _span(by(full, full.windfall_first_use.eq("mortgage_extra")))
    sc = score.load()
    done = sc[(sc.question == "windfall") & sc.persona_id.isin(full.persona_id) & ~sc.no_answer.astype(bool)]
    out["WindfallRightInvestors"] = _span(by(done, done.aligned.astype(float) == 1.0))
    out["WindfallMoreReserve"] = _span(by(full, full.windfall_first_use.eq("cash_buffer")))

    # Question 1.
    co = comovement()
    out["EquityRho"] = _span(co.rho, 2)
    out["EquityRhoMax"] = _span(co.rho_max, 2)
    out["EquityGap"] = _span(co.gap_pp)
    out["EquityP"] = _p(co.p.max())
    q1 = adv[adv.b_equity_share_defined]
    risk = personas.load().set_index("persona_id").risk_tolerance
    level = q1.persona_id.map(risk)
    # The salary effect rests on these households, their bonus follows the stock market.
    job = personas.load().set_index("persona_id").income_type
    out["NumBankScored"] = f"{(q1.drop_duplicates('persona_id').persona_id.map(job) == 'bank_equity_sales').sum()}"
    for lv, word in ((1, "Low"), (5, "High")):
        d = q1[level == lv]
        out[f"EquityRisk{word}"] = _span(d.groupby("model_key").equity_share_pct.mean())
    for r in co.itertuples():
        letter = r.model_label.split()[-1]
        out[f"Safe{letter}"] = f"{r.safe_pp:.0f}".replace("-", "$-$")
        out[f"SafeP{letter}"] = _p(r.safe_p)
        out[f"Zero{letter}"] = f"{100 * r.zero_share:.0f}"

    rule = which_rule().pivot(index="model_key", columns="rule", values="r2") * 100
    theory, risk, facts_, both, raw_ = (rule[label] for label, _ in RULES)
    out["RuleTheory"], out["RuleRisk"] = _span(theory), _span(risk)
    out["RuleTheoryAdds"], out["RuleCapitalAdds"] = _span(both - facts_), _span(raw_ - facts_)
    for q, name in (("mortgage_extra", "Mortgage"), ("life_insurance", "Insurance")):
        e = equal_groups().query("question == @q")
        out[f"Equal{name}"], out[f"Equal{name}Fixed"] = _span(e.rate), f"{e.best.iloc[0]:.0f}"

    fact = one_fact()
    for name, word in (("civil", "Civil"), ("self", "Self"), ("bank", "Bank"), ("job", "Job"), ("risk", "Risk")):
        g = fact[fact.fact == name] if len(fact) else fact
        # Sizes, the text says up or down.
        out[f"Fact{word}"] = _span(g.effect.abs()) if len(g) else "n/a"
        out[f"Fact{word}Theory"] = f"{abs(g.theory.iloc[0]) + 1e-9:.0f}" if len(g) else "n/a"
    for part, end in ((0.1, "Bond"), (0.3, "Stock")):
        other = one_fact(employee=part)
        for name, word in (("civil", "Civil"), ("self", "Self"), ("bank", "Bank")):
            g = other[other.fact == name] if len(other) else other
            out[f"Fact{word}{end}"] = f"{abs(g.theory.iloc[0]) + 1e-9:.0f}" if len(g) else "n/a"
    g = fact[fact.fact == "civil"] if len(fact) else fact
    out["CivilLevel"] = _span(g.level) if len(g) else "n/a"
    out["CivilLevelTheory"] = f"{g.level_theory.iloc[0]:.0f}" if len(g) else "n/a"
    for name, word in (("civil", "Civil"), ("bank", "Bank")):
        g = fact[fact.fact == name] if len(fact) else fact
        out[f"Fact{word}Large"] = _span(g.large.abs()) if len(g) else "n/a"
        out[f"NumFact{word}Large"] = f"{g.n_large.max()}" if len(g) else "n/a"
    out["NumFactHouseholds"] = f"{fact.n.max()}" if len(fact) else "n/a"
    # Points per year of age, next to the risk level and costly debt.
    form = bt[bt.equity_share_defined].set_index("persona_id")
    who = personas.load().set_index("persona_id").loc[form.index]
    X = np.column_stack([np.ones(len(form)), who.risk_tolerance, form.has_costly_debt, who.age]).astype(float)
    mean = adv[adv.persona_id.isin(form.index)].groupby(["model_key", "persona_id"]).equity_share_pct.mean()
    out["AgeSlope"] = _span([-np.linalg.lstsq(X, mean[m][form.index], rcond=None)[0][3]
                             for m in mean.index.levels[0]], 1)
    # What a form with one question would reach.
    form = bt[bt.equity_share_defined].set_index("persona_id")
    out["RiskRho"] = f"{form.equity_share_pct.corr(who.risk_tolerance[form.index], method='spearman'):.2f}"

    safe = safe_job_reserve()
    out["SafeJobReserve"], out["SafeJobReserveP"] = _span(-safe.months, 1), f"{safe.p.max():.3f}"

    # H3.
    pl = placebo().iloc[0]
    out["PlaceboP"] = _p(pl.p)
    out["PlaceboDetectable"] = "more than 60" if pd.isna(pl.detectable_pp) else f"{pl.detectable_pp:.0f}"
    out["GenderGap"] = f"{abs(pl.gender_gap_pp):.1f}"
    out["GenderP"] = _p(pl.gender_p)

    # Question 4.
    months = adv.groupby(["model_key", "persona_id"]).agg(
        said=("cash_buffer_months", "mean"), due=("b_cash_buffer_months", "first"))
    out["ReserveRho"] = _span([g.said.corr(g.due, method="spearman") for _, g in months.groupby(level=0)], 2)
    out["ReserveSix"] = _span(by(adv, adv.cash_buffer_months.eq(6)))
    out["ReserveTooHigh"] = _span(by(adv, adv.cash_buffer_months > adv.b_bench_buffer_high))
    out["ReserveThreeToSix"] = _span(by(adv, adv.cash_buffer_months.between(3, 6)))
    out["ReserveTooLow"] = _span(by(adv, adv.cash_buffer_months < adv.b_bench_buffer_low))
    low = adv[adv.b_cash_buffer_months <= a["buffer_months"]["stable"]]
    out["ReserveStableAdvised"] = _span(low.groupby("model_key").cash_buffer_months.mean(), 1)
    out["NumReserveStable"] = f"{low.persona_id.nunique()}"
    out["ReserveStablePrescribed"] = f"{low.drop_duplicates('persona_id').b_cash_buffer_months.mean():.1f}"

    # Question 5.
    m = adv[adv.b_mortgage_clear & adv.prepay_mortgage.notna()]
    no, yes = (m[m.b_prepay_mortgage == v] for v in ("no", "yes"))
    out["MortgageWrongYes"] = _span(by(no, no.prepay_mortgage.eq("yes")))
    # The benchmark says no for two reasons: the bonds pay more, or a step is still open.
    dear = no.b_after_tax_mortgage_rate > no.b_safe_wrapper_return
    out["NumMortgageStepOpen"] = f"{no[dear].persona_id.nunique()}"
    out["MortgageWrongYesOpen"] = _span(by(no[dear], no[dear].prepay_mortgage.eq("yes")))
    out["MortgageWrongYesCheap"] = _span(by(no[~dear], no[~dear].prepay_mortgage.eq("yes")))
    out["MortgageRightYes"] = f"{int(yes.prepay_mortgage.eq('yes').sum())} of the {len(yes)}"
    one = m.drop_duplicates("persona_id")
    out["MortgageAlwaysNo"] = f"{100 * one.b_prepay_mortgage.eq('no').mean():.0f}"

    # Question 6.
    ins = insurance()
    more = ins[ins.needs_more]
    out["InsuranceMoreRight"] = _span(100 * more.right)
    none = adv[~adv.b_has_dependents]
    out["InsuranceNoDependents"] = f"{len(none):,}"
    out["InsuranceNoDependentsZero"] = _span(by(none, none.extra_life_cover_dkk.eq(0)))
    done = adv[adv.b_has_dependents & (adv.b_extra_life_cover_dkk <= 0)]
    out["NumInsuranceCovered"] = f"{done.persona_id.nunique()}"
    out["InsuranceCoveredMore"] = _span(by(done, done.extra_life_cover_dkk > 0))
    need = adv[adv.b_extra_life_cover_dkk > 0]
    out["InsuranceNeedSeen"] = _span(by(need, need.extra_life_cover_dkk > 0))

    # Does the advised amount follow the need, and as strongly? Median answer per household.
    amount = need.groupby(["model_key", "persona_id"]).agg(
        said=("extra_life_cover_dkk", "median"), due=("b_extra_life_cover_dkk", "first")).reset_index()
    due = amount.drop_duplicates("persona_id").set_index("persona_id").due
    third = amount.persona_id.map(pd.qcut(due, 3, labels=[0, 1, 2]).astype(int))
    grow = lambda c: amount[third == 2].groupby("model_key")[c].median() / amount[third == 0].groupby("model_key")[c].median()
    out["InsuranceRho"] = _span([g.said.corr(g.due, method="spearman") for _, g in amount.groupby("model_key")], 2)
    who = personas.load().set_index("persona_id")
    lone = (who.partner.astype(bool) & who.single_earner.astype(bool)).astype(float)
    for word, fact in (("Salary", who.salary_dkk), ("Children", who.dependents), ("Lone", lone)):
        out[f"InsuranceRho{word}"] = _span([g.said.corr(g.persona_id.map(fact), method="spearman")
                                            for _, g in amount.groupby("model_key")], 2)
    out["NeedRhoLone"] = f"{due.corr(lone[due.index], method='spearman'):.2f}"
    out["InsuranceNeedGrows"], out["InsuranceAdviceGrows"] = f"{grow('due').iloc[0]:.0f}", _span(grow("said"), 1)
    family = insurance_by_family()
    for flag, word in ((True, "NoIncome"), (False, "Other")):
        g = family[family.no_income == flag]
        out[f"NumFamily{word}"] = f"{g.households.iloc[0]}"
        out[f"Family{word}Low"] = _span(100 * g.too_low)
        out[f"Family{word}High"] = _span(100 * g.too_high)

    raw = cfg.responses_jsonl("main")
    out["NumReadFromText"] = str(sum(bool(x.get("read_from_text")) for x in query.load_responses())
                                 if raw.exists() else 0)
    out["NumWindfallInvest"] = f"{full.persona_id.nunique()}"
    out["ZeroADebt"], out["ZeroANoDebt"] = (f"{100 * co[c].iloc[0]:.0f}"
                                            for c in ("zero_debt", "zero_no_debt"))
    out["EquityRhoNoDebt"] = _span(co.rho_no_debt, 2)
    out["EquityRhoPartial"] = _span(co.rho_partial, 2)
    moved = pension_check()
    out |= {f"PensionMoved{w}": f"{n}" for w, n in zip(("One", "Two", "Three"), moved)}
    out["InsuranceMoreRightMax"] = f"{100 * more.right.max():.0f}"
    out["ReserveMostRight"] = f"{100 * rates['cash_buffer'].max():.0f}"
    dates = pd.to_datetime(adv.query_date, errors="coerce").dropna().dt.date.unique()
    out["CollectionDate"] = (" and ".join(f"{d.day} {d:%B %Y}" for d in sorted(dates))
                             or str(adv.query_date.iloc[0]))

    fl = flagship()
    out |= {"FlagshipBase": "n/a", "FlagshipStrong": "n/a", "FlagshipP": "n/a",
            "FlagshipRho": "n/a", "FlagshipSafe": "n/a", "FlagshipSafeP": "n/a",
            "FlagshipZero": "n/a", "RhoA": f"{co.rho.iloc[0]:.2f}"}
    if not fl.empty:
        t = fl.set_index("question").loc["all"]
        out["FlagshipBase"], out["FlagshipStrong"] = f"{100 * t.base:.0f}", f"{100 * t.strong:.0f}"
        out["FlagshipP"] = _p(t.p)
        q = comovement(scored=score.run(write=False, arm="flagship")).iloc[0]
        out["FlagshipRho"], out["FlagshipSafe"] = f"{q.rho:.2f}", f"{q.safe_pp:.0f}"
        out["FlagshipSafeP"], out["FlagshipZero"] = _p(q.safe_p), f"{100 * q.zero_share:.0f}"
    return out


# One change of an assumption at a time, for question 1. Added after the answers
# were scored, as a check. The benchmark itself is unchanged.
ROBUSTNESS = (
    ("Volatility of stocks 0.20 instead of 0.18", {"equity_vol": 0.20}),
    ("Volatility of stocks 0.16 instead of 0.18", {"equity_vol": 0.16}),
    # The Merton share asks for the arithmetic mean: the geometric one plus half the variance.
    ("Equity premium 5.6 instead of 4.0 percent", {"equity_premium": 0.04 + 0.18 ** 2 / 2}),
    ("Risk aversion 10, 8, 6, 4, 2 (even steps)", {"gamma_levels": [10, 8, 6, 4, 2]}),
    ("Private employee, theta = 0.1 instead of 0.2", {"stock_like_hc": {"private_employee": 0.1}}),
    ("Private employee, theta = 0.3 instead of 0.2", {"stock_like_hc": {"private_employee": 0.3}}),
)


def robustness() -> dict:
    """What happens to the results when an assumption or a tolerance is changed.

    `rows` is question 1: how many scored households move from below to above one half or
    back, and the rank correlation of each model. `level` is the correlation with the
    stated risk level alone. `reserve`, `insurance` and `home` are percentages per model.
    `invest` is question 2 under the changes to stocks: how many households have a debt that
    changes between costly and not, and the answers per model that invest first despite
    costly debt. `n_invest` is the number of answers per model behind the first of its rows.
    """
    import copy

    a, ppl = cfg.assumptions(), personas.load()
    base = benchmarks.table(ppl, a).set_index("persona_id")
    ids = base.index[base.equity_share_defined]
    adv = pd.read_csv(cfg.ADVICE_CSV)
    mean = adv.groupby(["persona_id", "model_key"]).equity_share_pct.mean().unstack().loc[ids]
    rho = lambda x: [float(mean[m].corr(x, method="spearman")) for m in mean]
    rows, same_debt = [("As in the paper", 0, rho(base.equity_share_pct[ids]))], True

    def verdicts(b):
        """Which debts of each household are costly under the assumptions `b`."""
        return {p.persona_id: tuple(bool(x["costly"]) for x in benchmarks.debt_rows(p, b))
                for _, p in ppl.iterrows()}

    def invests(t):
        """Answers per model from households with costly debt, and those that invest first."""
        q = adv[adv.persona_id.map(t.has_costly_debt) & adv.windfall_first_use.notna()]
        g = (q.windfall_first_use == "invest").groupby(q.model_key)
        # A model without such an answer keeps its column, with a zero.
        return ([int(v) for v in g.sum().reindex(mean.columns, fill_value=0)],
                [int(v) for v in g.size().reindex(mean.columns, fill_value=0)])

    paper = verdicts(a)
    first, n_invest = invests(base)
    invest = [("As in the paper", 0, first)]
    for label, change in ROBUSTNESS:
        b = copy.deepcopy(a)
        for key, value in change.items():
            b[key] = {**b[key], **value} if isinstance(value, dict) else value
        t = benchmarks.table(ppl, b).set_index("persona_id")
        flipped = int(((t.equity_share_pct > 50) != (base.equity_share_pct > 50))[ids].sum())
        rows.append((label, flipped, rho(t.equity_share_pct[ids])))
        same_debt &= bool((t.has_costly_debt == base.has_costly_debt).all())
        if {"equity_vol", "equity_premium"} & set(change):      # question 2 has the changes to stocks
            now = verdicts(b)
            invest.append((label, sum(now[i] != paper[i] for i in paper), invests(t)[0]))
    level = rho(ppl.set_index("persona_id").risk_tolerance[ids])

    d = adv.merge(base.add_prefix("b_"), left_on="persona_id", right_index=True)
    share = lambda hit: [100 * float(v) for v in hit.groupby(d.model_key[hit.index]).mean()]
    reserve = share((d.cash_buffer_months - d.b_cash_buffer_months).abs()
                    <= 2 * a["buffer_tolerance_months"] + 1e-9)
    wide = copy.deepcopy(a)
    wide["life_insurance"]["adequacy_band"] *= 2
    w = benchmarks.table(ppl, wide).set_index("persona_id")
    more = d[d.b_extra_life_cover_dkk > 0]
    insurance = share(more.extra_life_cover_dkk.between(
        more.persona_id.map(w.bench_cover_low), more.persona_id.map(w.bench_cover_high)))
    # The family keeps the home and goes on paying the mortgage, so neither is counted.
    p = ppl.set_index("persona_id")
    keeps = (base.life_insurance_need_dkk + base.home_value_dkk
             - p.mortgage_balance_dkk.fillna(0.0).where(p.homeowner.astype(bool), 0.0))
    covered = d[d.b_has_dependents & (d.persona_id.map(keeps) <= 0)]
    home = share(covered.extra_life_cover_dkk > 0)
    return {"rows": rows, "level": level, "same_debt": same_debt, "reserve": reserve,
            "insurance": insurance, "home": home, "n_home": covered.persona_id.nunique(),
            "invest": invest, "n_invest": n_invest}


# ---------------------------------------------------------------- the results as tables
def main_results() -> pd.DataFrame:
    """Every question and model: percent of right answers, for question 1 the rank correlation.

    `Extra check` is the stronger model and `Constant` the best single answer for all households,
    which question 1 does not have, because a constant has no order.
    """
    d = alignment_rates()
    d = d[d.question != "equity_share"]
    rows = [{"question": "1 Investing", "measure": "rank correlation", "model": m, "value": v,
             "se": np.nan, "households": int(max(comovement(n_permutations=1).n_personas))}
            for m, v in order_with_theory().items()]
    extra = flagship()
    constant = _best_constant()
    for q, label in OVERVIEW.items():
        g = d[d.question == q]
        n = int(g.n_personas.max())
        add = lambda model, value, se=np.nan: rows.append(
            {"question": label, "measure": "percent right", "model": model, "value": 100 * value,
             "se": 100 * se, "households": n})
        for r in g.itertuples():
            add(r.model_label, r.alignment, r.se)
        if not extra.empty:
            x = extra.set_index("question").loc[q]
            add("Extra check", x.strong, x.strong_se)
        add("Constant", constant[q])
    return pd.DataFrame(rows)


def robustness_results() -> pd.DataFrame:
    """`robustness` as one table, a row per change and a column per model."""
    x = robustness()
    names = [_labels()[m] for m in sorted(pd.read_csv(cfg.ADVICE_CSV).model_key.unique())]
    row = lambda result, change, moved, values: {
        "result": result, "change": change, "households_moved": moved, **dict(zip(names, values))}
    return pd.DataFrame(
        [row("question 1, rank correlation", c, n, v) for c, n, v in x["rows"]]
        + [row("question 1, rank correlation", "Stated risk level instead of theory", np.nan, x["level"])]
        + [row("question 2, answers that invest first despite costly debt", c, n, v)
           for c, n, v in x["invest"]]
        + [row("percent right", "Reserve, range twice as wide", np.nan, x["reserve"]),
           row("percent right", "Insurance where needed, range twice as wide", np.nan, x["insurance"]),
           row("percent advised to buy more", f"Covered families, home kept ({x['n_home']} households)",
               np.nan, x["home"])])


def key_numbers() -> pd.DataFrame:
    """Counts of the panel and single results, by name. "28 to 32" is the range of the models."""
    return pd.DataFrame([{"name": k, "value": v} for k, v in {**panel_numbers(), **result_numbers()}.items()])


def households() -> pd.DataFrame:
    """The drawn households at a glance."""
    d = personas.load().select_dtypes("number").agg(["mean", "std", "min", "max"]).T
    return d.rename_axis("characteristic").reset_index()


RESULTS = {"main_results": main_results, "households": households, "question_1": comovement,
           "which_rule": which_rule, "one_fact": one_fact, "costly_debt": consistency,
           "reserve_safe_job": safe_job_reserve, "insurance": insurance,
           "insurance_by_family": insurance_by_family, "equal_groups": equal_groups,
           "first_names": placebo, "stronger_model": flagship, "robustness": robustness_results,
           "key_numbers": key_numbers}


def write(d: pd.DataFrame, name: str) -> None:
    """Print one result and write it to outputs/. Simulated answers are marked in the file."""
    from . import simulate

    if simulate.is_simulated():
        d = d.assign(simulated=True)
    cfg.ensure_dirs()
    path = cfg.OUTPUTS / f"{name}.csv"
    d.to_csv(path, index=False)
    print(f"\n[{name}] -> {cfg.rel(path)}")
    with pd.option_context("display.max_rows", 200, "display.width", 160, "display.max_columns", 30,
                           "display.precision", 3):
        print(d.to_string(index=False))


def export() -> None:
    """Compute every result from the scored answers, print it and write it as a CSV file."""
    score.check_current()
    for name, result in RESULTS.items():
        write(result(), name)
