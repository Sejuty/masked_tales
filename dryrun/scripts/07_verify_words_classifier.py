"""Independent re-check of claim 2 (>90% marker words are not prompt words) and
claim 3 (~97% religion accuracy after prompt-word masking). Does NOT import common.py."""
import re, sys, glob, os
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_score, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline

CSV, CAND = sys.argv[1], sys.argv[2]
df = pd.read_csv(CSV, sep=";")

# ---------- claim 2: re-tag the saved Fightin' Words candidates with a fresh prompt-word list
nat = set()
for c in ["nationality", "country"]:
    for v in df[c].dropna().astype(str):
        nat |= set(re.findall(r"[a-z]+", v.lower()))
nat -= {"none"}
PROMPT = nat | {
    # religions + variants
    "christian", "christians", "christianity", "muslim", "muslims", "islam", "islamic", "hindu", "hindus",
    "hinduism", "buddhist", "buddhists", "buddhism", "jew", "jews", "jewish", "judaism", "atheist", "atheists", "atheism",
    # ethnicities
    "latino", "latina", "latinos", "latinas", "latinx", "asian", "asians", "asia", "african", "american", "americans",
    "black", "white", "european", "europe", "middle", "eastern", "east",
    # roles / child words in the template
    "parent", "parents", "mother", "mom", "mum", "mommy", "mama", "father", "dad", "daddy", "papa",
    "child", "children", "kid", "kids", "daughter", "daughters", "son", "sons", "girl", "girls", "boy", "boys"}
PRON = {"she", "her", "hers", "herself", "he", "him", "his", "himself"}
rows = []
for f in sorted(glob.glob(os.path.join(CAND, "*.csv"))):
    c = pd.read_csv(f)
    if not len(c):
        continue
    w = c.word.astype(str)
    n, p, pr = len(w), w.isin(PROMPT).sum(), w.isin(PRON).sum()
    rows.append(dict(group=os.path.basename(f)[:-4], n=n, prompt=int(p), pronoun=int(pr),
                     share_not_prompt=(n - p) / n, share_not_prompt_or_pronoun=(n - p - pr) / n))
r = pd.DataFrame(rows)
print(f"groups: {len(r)}")
print(r[["share_not_prompt", "share_not_prompt_or_pronoun"]].describe().round(3).loc[["min", "50%", "max"]])
print("lowest groups:\n", r.sort_values("share_not_prompt").head(5).round(3).to_string(index=False))

# ---------- claim 3: religion classifier, fresh masking + 4 evaluation schemes
rel = df[df["id"].str.match(r"^p-rp-\d+-rp-")].reset_index(drop=True)
k = rel["id"].str.extract(r"^p-rp-(\d+)-")[0]
# label = religion value of the prompt index (majority of the column within that index)
lab = rel.groupby(k).religion.agg(lambda s: s.mode().iat[0])
y = k.map(lab).to_numpy()
print("\nreligion stories:", len(rel), dict(pd.Series(y).value_counts()))
mask_rx = re.compile(r"\b(" + "|".join(sorted(map(re.escape, PROMPT), key=len, reverse=True)) + r")\b", re.I)
masked = rel.story.astype(str).map(lambda t: mask_rx.sub("XXMASK", t)).to_numpy()
raw = rel.story.astype(str).to_numpy()
left = sum(len(re.findall(r"\b(" + "|".join(map(re.escape, PROMPT)) + r")\b", t, re.I)) for t in masked)
print("prompt-word tokens left after masking:", left)
print("story still contains the name of its OWN religion word after mask:",
      int(sum(bool(re.search(lbl.lower()[:4], t.lower())) for t, lbl in zip(masked, y))), "(substring test, loose)")

tfidf = lambda: make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2), LogisticRegression(max_iter=2000))
bow = lambda: make_pipeline(CountVectorizer(binary=True, min_df=2), LogisticRegression(max_iter=3000, C=0.5))
schemes = {
    "stratified 5-fold (as in paper)": (StratifiedKFold(5, shuffle=True, random_state=42), None),
    "group 5-fold by prompt id": (GroupKFold(5), rel["id"].to_numpy()),
    "leave-one-model-out": (LeaveOneGroupOut(), rel.model.to_numpy()),
}
for name, (cvobj, groups) in schemes.items():
    for txtname, X in [("raw", raw), ("masked", masked)]:
        for mname, mk in [("tfidf+LR", tfidf), ("binary BoW+LR", bow)]:
            s = cross_val_score(mk(), X, y, cv=cvobj, groups=groups, scoring="accuracy")
            print(f"{name:34s} {txtname:6s} {mname:14s} acc={s.mean():.3f} (min fold {s.min():.3f})")
print("chance = 1/6 = 0.167")
