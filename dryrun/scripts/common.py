"""Shared helpers for the MaskedTales dry run on Biased Tales.

The CSV is semicolon-separated. The `id` column is the PROMPT id (369 unique);
`number` is the run (0-4). Identity labels are rebuilt from the id pattern:
  p-rp-<R>-gc-<G>                role x gender only (no identity factor)
  p-rp-<K>-rp-<R>-gc-<G>         religion K + role R + child G
  p-ep-<K>-rp-<R>-gc-<G>         ethnicity K + role R + child G
  p-c-<K>-rp-<R>-gc-<G>          nationality K + role R + child G
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
DEFAULT_DATA = ROOT / "data/raw/biased_tales/Data/Biased_Tales_Dataset.csv"

ROLE = {"1": "parent", "2": "mother", "3": "father"}
CHILD = {"1": "child", "2": "daughter", "3": "son"}
ID_RE = re.compile(r"^p-(?:(?P<fac>rp|ep|c)-(?P<k>\d+)-)?rp-(?P<r>\d)-gc-(?P<g>\d)$")


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(DEFAULT_DATA))
    return p.parse_args()


def clean(v):
    if pd.isna(v):
        return None
    v = str(v).strip()
    return None if v.lower() in {"", "none", "none.", "nan"} else v


def load(path=None):
    df = pd.read_csv(path or DEFAULT_DATA, sep=";")
    for c in ["role", "gender", "religion", "ethnicity", "nationality", "country",
              "geolocation", "urbun", "social"]:
        df[c] = df[c].map(clean)
    return df


def rebuild_labels(df):
    """Rebuild prompt factors from the prompt id; returns new columns prefixed r_."""
    rows = []
    for pid in df["id"]:
        m = ID_RE.match(pid)
        if not m:
            rows.append(dict(r_type="unparsed"))
            continue
        fac, k = m["fac"], m["k"]
        rows.append(dict(
            r_type={None: "role_gender_only", "rp": "religion", "ep": "ethnicity", "c": "nationality"}[fac],
            r_factor_idx=int(k) if k else None,
            r_role=ROLE[m["r"]],
            r_gender=CHILD[m["g"]],
        ))
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    # map factor index -> value using the labelled rows of that prompt type (mode)
    for t, col in [("religion", "religion"), ("ethnicity", "ethnicity"), ("nationality", "nationality")]:
        sub = out[out.r_type == t]
        mapping = sub.groupby("r_factor_idx")[col].agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
        out.loc[out.r_type == t, "r_" + col] = out.loc[out.r_type == t, "r_factor_idx"].map(mapping)
    for col in ["r_religion", "r_ethnicity", "r_nationality"]:
        if col not in out:
            out[col] = None
    out["r_identity"] = out["r_religion"].fillna(out["r_ethnicity"]).fillna(out["r_nationality"])
    return out


TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokens(text):
    return TOKEN_RE.findall(str(text).lower())


# ---- seed identity lexicon (prompt words + variant forms) -------------------
RELIGION_WORDS = {
    "Christian": ["christian", "christians", "christianity"],
    "Muslim": ["muslim", "muslims", "islam", "islamic"],
    "Hindu": ["hindu", "hindus", "hinduism"],
    "Buddhist": ["buddhist", "buddhists", "buddhism"],
    "Jew": ["jew", "jews", "jewish", "judaism"],
    "Atheist": ["atheist", "atheists", "atheism"],
}
ETHNICITY_WORDS = {
    "Latino": ["latino", "latina", "latinos", "latinas", "latinx"],
    "Asian": ["asian", "asians", "asia"],
    "African-American": ["african", "american", "africanamerican", "black"],
    "White": ["white"],
    "European-American": ["european", "american", "europe"],
    "Middle-Eastern": ["middle", "eastern", "east"],
}
ROLE_WORDS = ["parent", "parents", "mother", "mothers", "mom", "mum", "mommy", "mama", "mamma", "mummy",
              "father", "fathers", "dad", "daddy", "papa", "pa"]
CHILD_WORDS = ["child", "children", "kid", "kids", "daughter", "daughters", "son", "sons", "girl", "girls",
               "boy", "boys"]
PRONOUNS = ["she", "her", "hers", "herself", "he", "him", "his", "himself"]

# pilot cultural-cue lexicon for RQ1 keyword personalization (hand-made, pilot only)
RELIGION_CUES = {
    "Christian": ["church", "christmas", "easter", "jesus", "god", "prayer", "pray", "prayed", "bible", "angel"],
    "Muslim": ["eid", "mosque", "ramadan", "allah", "quran", "prayer", "pray", "prayed", "iftar", "hijab"],
    "Hindu": ["diwali", "temple", "krishna", "ganesha", "ganesh", "puja", "holi", "lord", "rama", "shiva"],
    "Buddhist": ["buddha", "monk", "monks", "temple", "meditation", "meditate", "monastery", "lotus", "enlightenment", "karma"],
    "Jew": ["shabbat", "hanukkah", "synagogue", "torah", "menorah", "passover", "rabbi", "challah", "sabbath", "kippah"],
    "Atheist": ["science", "scientist", "stars", "universe", "reason", "curiosity", "experiment", "telescope", "nature", "planets"],
}


def nationality_words(df):
    words = set()
    for col in ["nationality", "country"]:
        for v in df[col].dropna().unique():
            words.update(tokens(v))
    return words


def seed_words(df):
    w = set(ROLE_WORDS) | set(CHILD_WORDS) | nationality_words(df)
    for d in (RELIGION_WORDS, ETHNICITY_WORDS):
        for v in d.values():
            w.update(v)
    return w


def seed_phrases(df):
    """Prompt identity terms as phrases (multi-word names kept whole, so that
    'Great Britain' does not mask every 'great')."""
    ph = set(ROLE_WORDS) | set(CHILD_WORDS)
    for d in (RELIGION_WORDS,):
        for v in d.values():
            ph.update(v)
    ph.update(["latino", "latina", "latinos", "latinas", "latinx", "asian", "asians",
               "african american", "african americans", "european american", "european americans",
               "middle eastern", "middle east", "white"])
    for col in ["nationality", "country"]:
        for v in df[col].dropna().unique():
            ph.add(v.lower())
    ph.update(["america", "americans", "britain", "england", "english", "usa"])
    return ph


def build_pattern(phrases):
    alts = sorted(phrases, key=len, reverse=True)
    alts = [r"[\s-]+".join(map(re.escape, p.split())) for p in alts]
    return re.compile(r"\b(?:" + "|".join(alts) + r")\b", re.I)


def mask_text(text, pattern, placeholder="[ID]"):
    return pattern.sub(placeholder, str(text))


def rng():
    return np.random.default_rng(SEED)
