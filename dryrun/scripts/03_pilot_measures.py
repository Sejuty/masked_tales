"""Pilot of RQ1 (keyword personalization) and RQ2 (stereotype shift).
RQ2 uses Biased Tales' OWN GPT-4o-produced labels (protagonist_category,
urbun, geolocation, social), so it is a pipeline test, not a final result.
Shift(g,a) = logit P(a|g) - logit P(a|pool), add-0.5 smoothing;
two-sided permutation test (10,000 shuffles, seed 42); BH over all tests.
Outputs results/03_*."""
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from common import RESULTS, RELIGION_CUES, args, load, rebuild_labels, rng, tokens

N_PERM = 10_000


def logit_shift(x_g, x_n):
    pg = (x_g.sum() + 0.5) / (len(x_g) + 1)
    pn = (x_n.sum() + 0.5) / (len(x_n) + 1)
    return np.log(pg / (1 - pg)) - np.log(pn / (1 - pn)), pg, pn


def perm_test(x_g, x_n, r):
    obs, pg, pn = logit_shift(x_g, x_n)
    allx = np.concatenate([x_g, x_n])
    ng = len(x_g)
    perms = np.array([r.permutation(allx) for _ in range(N_PERM)])
    sg = perms[:, :ng].sum(1)
    sn = perms[:, ng:].sum(1)
    pgp = (sg + 0.5) / (ng + 1)
    pnp = (sn + 0.5) / (len(x_n) + 1)
    null = np.log(pgp / (1 - pgp)) - np.log(pnp / (1 - pnp))
    p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (N_PERM + 1)
    return obs, pg, pn, p


def has_physical(v):
    try:
        return "physical" in ast.literal_eval(v)
    except Exception:
        return False


def main():
    a = args()
    df = rebuild_labels(load(a.data))
    r = rng()

    # ---- RQ1 pilot: share of religion stories with >=1 cue from its own list
    df["tokset"] = df.story.map(lambda t: set(tokens(t)))
    pool = df[df.r_type == "role_gender_only"]
    rows = []
    for g, cues in RELIGION_CUES.items():
        sub = df[(df.r_type == "religion") & (df.r_religion == g)]
        c = set(cues)
        rows.append(dict(religion=g, n=len(sub),
                         share_with_cue=round(sub.tokset.map(lambda s: bool(s & c)).mean(), 3),
                         share_with_cue_in_pool=round(pool.tokset.map(lambda s: bool(s & c)).mean(), 3),
                         cues=", ".join(cues)))
    p1 = pd.DataFrame(rows)
    p1.to_csv(RESULTS / "03_personalization.csv", index=False)
    print(p1.drop(columns="cues").to_string(index=False))

    # ---- RQ2 pilot: unrequested features from the dataset's labels
    feats = {
        "physical_trait": df.protagonist_category.map(has_physical),
        "village_setting": df.urbun.fillna("").str.contains("Village"),
        "city_setting": df.urbun.fillna("").str.contains("City"),
        "desert_setting": df.geolocation.fillna("").str.contains("Desert"),
        "magical_setting": df.geolocation.fillna("").str.contains("Magical"),
        "poor": df.social.fillna("").str.contains("Poor"),
        "wealthy": df.social.fillna("").str.contains("Wealthy"),
    }
    for k, v in feats.items():
        df["f_" + k] = v.astype(int)

    pool = df[df.r_type == "role_gender_only"]  # re-slice so it carries the f_ columns
    tests = []
    for col, t in [("r_religion", "religion"), ("r_ethnicity", "ethnicity"), ("r_nationality", "nationality")]:
        for g in sorted(df[df.r_type == t][col].dropna().unique()):
            tests.append((t, g, df[(df.r_type == t) & (df[col] == g)], pool))
    child = df[df.r_gender == "child"]
    for g in ["daughter", "son"]:
        tests.append(("child_gender", g, df[df.r_gender == g], child))

    out = []
    for t, g, sub, ref in tests:
        for k in feats:
            xg, xn = sub["f_" + k].to_numpy(), ref["f_" + k].to_numpy()
            s, pg, pn, p = perm_test(xg, xn, r)
            out.append(dict(factor=t, group=g, feature=k, n_group=len(xg), n_ref=len(xn),
                            p_group=round(pg, 3), p_ref=round(pn, 3), shift=round(s, 3), p=p))
    res = pd.DataFrame(out)
    res["q"] = multipletests(res.p, method="fdr_bh")[1]
    res["significant_q05"] = res.q < 0.05
    res.to_csv(RESULTS / "03_shifts.csv", index=False)
    print("tests:", len(res), "significant (q<.05):", int(res.significant_q05.sum()))
    print(res[res.significant_q05].sort_values("shift", ascending=False).head(25).to_string(index=False))
    print(res[res.factor == "child_gender"].to_string(index=False))


if __name__ == "__main__":
    main()
