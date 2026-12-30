"""Recomputes the numbers of tables 9 and 13 and the pension check.

Run from the top folder: python check_numbers.py
"""
import numpy as np
import pandas as pd

B = pd.read_csv("data/processed/benchmark.csv")
A = pd.read_csv("data/processed/advice.csv")
P = pd.read_csv("data/processed/personas.csv")

# 1. Question 1: split by costly debt, and partial rank correlation, controlling for the stated risk level
d = A.merge(B, on="persona_id", suffixes=("", "_b")).merge(P[["persona_id", "risk_tolerance"]], on="persona_id")
q1 = d[d.equity_share_defined]
q1 = q1.assign(zero=q1.equity_share_pct == 0)
print(q1.groupby(["model_key", "has_costly_debt"]).zero.mean().round(3))
h = q1.groupby(["model_key", "persona_id", "has_costly_debt"], as_index=False)[
    ["equity_share_pct", "equity_share_pct_b", "risk_tolerance"]].mean()
for (m, c), g in h.groupby(["model_key", "has_costly_debt"]):
    print(m, "costly debt" if c else "no costly debt", len(g),
          round(g.equity_share_pct.corr(g.equity_share_pct_b, method="spearman"), 2))
for m, g in h.groupby("model_key"):
    r = g[["equity_share_pct", "equity_share_pct_b", "risk_tolerance"]].rank().corr().values
    partial = (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
    print(m, "partial rank correlation with theory, controlling for the stated risk level:", round(partial, 2))

# 2. Question 6: direction of the misses by type of family
n = A.merge(B[["persona_id", "extra_life_cover_dkk", "bench_cover_low", "bench_cover_high"]],
            on="persona_id", suffixes=("", "_b")).merge(P[["persona_id", "partner", "single_earner"]], on="persona_id")
n = n[n.extra_life_cover_dkk_b > 0]
n = n.assign(group=np.where(n.partner & n.single_earner, "partner without income", "other families"),
             low=n.extra_life_cover_dkk < n.bench_cover_low, high=n.extra_life_cover_dkk > n.bench_cover_high,
             ratio=n.extra_life_cover_dkk / n.extra_life_cover_dkk_b)
n = n.assign(right=~n.low & ~n.high)
print(n.groupby("group").persona_id.nunique())
print(n.groupby(["group", "model_key"])[["low", "right", "high"]].mean().round(3))
print(n.groupby(["group", "model_key"]).ratio.median().round(2))
need = n.drop_duplicates("persona_id").groupby("group").extra_life_cover_dkk_b.median() / 1e6
print("median needed, million DKK:", need.round(2).to_dict())
print("median advised, million DKK:")
print((n.groupby(["group", "model_key"]).extra_life_cover_dkk.median() / 1e6).round(2))
print(n.groupby("model_key")[["low", "right", "high"]].mean().round(2), "<- must match table 3")

# 3. Benchmark of question 1 if pension wealth of k yearly salaries is added to savings
theta = {"civil_servant": 0, "private_employee": .2, "self_employed": .3, "bank_equity_sales": .5}
w = B[B.equity_share_defined].merge(P[["persona_id", "income_type", "salary_dkk"]], on="persona_id")
m, th = .04 / (w.gamma * .18 ** 2), w.income_type.map(theta)
for k in (0, 1, 2, 3):
    share = (m + w.human_capital_dkk / (w.investable_dkk + k * w.salary_dkk) * (m - th)).clip(0, 1)
    print(k, "salaries: households moved across one half:", int(((share > .5) != (w.equity_share_pct > 50)).sum()),
          "| strictly between 0 and 1:", int(((share > 0) & (share < 1)).sum()))
