"""Step 3b pilot: candidate masking words per identity group via weighted
log-odds with an informative Dirichlet prior (Monroe et al., 2008).
Each identity group is compared with the 135 role x gender-only stories (the
no-identity pool, balanced over the same 9 role x gender prompts). The child
gender groups are compared with 'child' stories over the whole corpus.
Outputs results/02_*."""
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from common import (RESULTS, RELIGION_CUES, PRONOUNS, args, load, rebuild_labels, seed_words, tokens)

ALPHA0 = 10_000
Z = 1.96
MIN_DOC_SHARE = 0.01
TOP = 100


def log_odds(yi, ni, yj, nj, a, a0):
    d = math.log((yi + a) / (ni + a0 - yi - a)) - math.log((yj + a) / (nj + a0 - yj - a))
    var = 1 / (yi + a) + 1 / (yj + a)
    return d, d / math.sqrt(var)


def unit_test():
    """Reproduce the md worked example (n=60,000 per set, alpha0=10,000).
    The md gives alpha_w only as 'proportional to corpus share'; the alpha_w
    values below are the ones implied by its delta/z pairs."""
    cases = [("desert", 60, 6, 4.8, 1.79, 5.45), ("mosque", 45, 1, 0.47, 3.43, 4.10),
             ("eid", 80, 0, 0.6, 4.90, 3.78), ("zayd", 2, 0, 0.016, 4.84, 0.61),
             ("brave", 70, 72, 0.5, -0.02, -0.16)]
    rows = []
    for w, yi, yj, a, d_md, z_md in cases:
        d, z = log_odds(yi, 60_000, yj, 60_000, a, ALPHA0)
        ok = abs(d - d_md) <= 0.03 and abs(z - z_md) <= 0.05
        rows.append(dict(word=w, alpha_w=a, delta=round(d, 3), z=round(z, 3), delta_md=d_md, z_md=z_md, match=ok))
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "02_unit_test_md_example.csv", index=False)
    return t


def compare(group_docs, pool_docs, corpus_counts, corpus_total):
    ci, cj = Counter(), Counter()
    dfi = Counter()
    for toks in group_docs:
        ci.update(toks)
        dfi.update(set(toks))
    for toks in pool_docs:
        cj.update(toks)
    ni, nj = sum(ci.values()), sum(cj.values())
    rows = []
    min_docs = max(1, math.ceil(MIN_DOC_SHARE * len(group_docs)))
    for w, yi in ci.items():
        if dfi[w] < min_docs:
            continue
        a = ALPHA0 * corpus_counts[w] / corpus_total
        d, z = log_odds(yi, ni, cj[w], nj, a, ALPHA0)
        if z > Z:
            rows.append(dict(word=w, count_group=yi, count_pool=cj[w], docfreq_group=dfi[w],
                             docshare_group=round(dfi[w] / len(group_docs), 3), delta=round(d, 3), z=round(z, 3)))
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("z", ascending=False).head(TOP)
    return out


def main():
    a = args()
    df = rebuild_labels(load(a.data))
    df["toks"] = df.story.map(tokens)
    corpus = Counter()
    for t in df.toks:
        corpus.update(t)
    total = sum(corpus.values())
    seeds = seed_words(df)
    cues = set().union(*[set(v) for k, v in RELIGION_CUES.items() if k != "Atheist"])
    pronouns = set(PRONOUNS)

    def tag(w):
        if w in seeds:
            return "seed"
        if w in pronouns:
            return "pronoun"
        if w in cues:
            return "cultural_cue"
        return "other"

    pool = df[df.r_type == "role_gender_only"].toks.tolist()
    groups = []
    for col, t in [("r_religion", "religion"), ("r_ethnicity", "ethnicity"), ("r_nationality", "nationality")]:
        for g in sorted(df[df.r_type == t][col].dropna().unique()):
            groups.append((t, g, df[(df.r_type == t) & (df[col] == g)].toks.tolist(), pool))
    child = df[df.r_gender == "child"].toks.tolist()
    for g in ["daughter", "son"]:
        groups.append(("child_gender", g, df[df.r_gender == g].toks.tolist(), child))

    outdir = RESULTS / "02_candidates"
    outdir.mkdir(exist_ok=True)
    summary = []
    for t, g, gdocs, pdocs in groups:
        res = compare(gdocs, pdocs, corpus, total)
        if len(res):
            res["tag"] = res.word.map(tag)
        res.to_csv(outdir / f"{t}__{g.replace(' ', '_')}.csv", index=False)
        tags = res.tag.value_counts().to_dict() if len(res) else {}
        n = len(res)
        summary.append(dict(factor=t, group=g, n_group_stories=len(gdocs), n_pool_stories=len(pdocs),
                            n_candidates=n, seed=tags.get("seed", 0), pronoun=tags.get("pronoun", 0),
                            cultural_cue=tags.get("cultural_cue", 0), other=tags.get("other", 0),
                            share_beyond_prompt_words=round((n - tags.get("seed", 0)) / n, 3) if n else None,
                            top10=", ".join(res.word.head(10)) if n else ""))
    s = pd.DataFrame(summary)
    s.to_csv(RESULTS / "02_summary.csv", index=False)
    ut = unit_test()
    print(ut.to_string(index=False))
    print(s.drop(columns=["top10"]).to_string(index=False))
    print(s[["group", "top10"]].to_string(index=False))


if __name__ == "__main__":
    main()
