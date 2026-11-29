"""Step 5c pilot (RQ3): can a classifier still guess the prompt identity after
masking? TF-IDF + logistic regression, stratified 5-fold CV, seed 42.

Text versions:
  raw          original story
  seed         prompt identity terms (+ pronouns for the gender target) -> [ID]
  seed_cue     seed + significant candidate words from script 02 tagged
               seed / cultural_cue / pronoun for this factor's groups
  all_cand     every top-100 candidate word of this factor's groups masked.
               This also removes AI choices (village, desert, names), so it is
               NOT the study's mask; it bounds how much identity signal the
               candidate lists carry.
Outputs results/04_*."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from common import PRONOUNS, RESULTS, SEED, args, build_pattern, load, mask_text, rebuild_labels, seed_phrases

CAND = RESULTS / "02_candidates"


def candidates(factor, tags=None):
    words = set()
    for f in CAND.glob(f"{factor}__*.csv"):
        c = pd.read_csv(f)
        if len(c) == 0:
            continue
        if tags is not None:
            c = c[c.tag.isin(tags)]
        words.update(c.word.astype(str))
    return words


def cv(texts, y):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    acc, f1 = [], []
    for tr, te in skf.split(texts, y):
        m = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2),
                          LogisticRegression(max_iter=2000, random_state=SEED))
        m.fit(texts[tr], y[tr])
        p = m.predict(texts[te])
        acc.append(accuracy_score(y[te], p))
        f1.append(f1_score(y[te], p, average="macro"))
    return np.mean(acc), np.std(acc), np.mean(f1)


def top_features(texts, y, k=15):
    m = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2),
                      LogisticRegression(max_iter=2000, random_state=SEED))
    m.fit(texts, y)
    vec, lr = m.steps[0][1], m.steps[1][1]
    names = np.array(vec.get_feature_names_out())
    rows = []
    for i, cls in enumerate(lr.classes_):
        coef = lr.coef_[i] if len(lr.classes_) > 2 else (lr.coef_[0] if i == 1 else -lr.coef_[0])
        for j in np.argsort(coef)[::-1][:k]:
            rows.append(dict(cls=cls, feature=names[j], coef=round(float(coef[j]), 3)))
    return pd.DataFrame(rows)


def main():
    a = args()
    df = rebuild_labels(load(a.data))
    seeds = seed_phrases(df)
    targets = [
        ("child_gender", "r_gender", df, True),
        ("role", "r_role", df, False),
        ("religion", "r_religion", df[df.r_type == "religion"], False),
        ("ethnicity", "r_ethnicity", df[df.r_type == "ethnicity"], False),
        ("nationality", "r_nationality", df[df.r_type == "nationality"], False),
    ]
    rows, leaks = [], []
    for name, col, sub, mask_pron in targets:
        sub = sub.reset_index(drop=True)
        y = sub[col].to_numpy()
        base = seeds | (set(PRONOUNS) if mask_pron else set())
        fac = name if name != "role" else None
        cue_words = candidates(fac, ["seed", "cultural_cue", "pronoun"]) if fac else set()
        all_words = candidates(fac) if fac else set()
        if not mask_pron:  # pronouns only masked for the gender target
            cue_words -= set(PRONOUNS)
            all_words -= set(PRONOUNS)
        versions = {"raw": None, "seed": base, "seed_cue": base | cue_words, "all_cand": base | all_words}
        maj = pd.Series(y).value_counts(normalize=True).iloc[0]
        k = len(set(y))
        for v, words in versions.items():
            if words is None:
                texts = sub.story.astype(str).to_numpy()
            else:
                pat = build_pattern(words)
                texts = np.array([mask_text(t, pat) for t in sub.story])
                leaks.append(dict(target=name, version=v, n_masked_terms=len(words),
                                  leaked_tokens=int(sum(len(pat.findall(t.replace("[ID]", " "))) for t in texts))))
            m, s, f1 = cv(texts, y)
            rows.append(dict(target=name, version=v, n=len(y), classes=k, acc_mean=round(m, 3), acc_sd=round(s, 3),
                             macro_f1=round(f1, 3), majority=round(maj, 3), chance=round(1 / k, 3),
                             residual_vs_majority=round(m - maj, 3)))
            print(rows[-1], flush=True)
            if v == "seed":
                top_features(texts, y).to_csv(RESULTS / f"04_top_features_{name}_seedmasked.csv", index=False)
    pd.DataFrame(rows).to_csv(RESULTS / "04_classifier.csv", index=False)
    pd.DataFrame(leaks).to_csv(RESULTS / "04_leak_check.csv", index=False)
    print(pd.DataFrame(leaks).to_string(index=False))


if __name__ == "__main__":
    main()
