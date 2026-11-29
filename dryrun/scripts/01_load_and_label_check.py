"""Step 2 (label check): rebuild identity labels from the prompt id and compare
with the dataset's own label columns. Outputs results/01_*."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts run with python -I

import pandas as pd

from common import RESULTS, args, load, rebuild_labels, tokens, RELIGION_WORDS

a = args()
df = rebuild_labels(load(a.data))
out = {}

out["rows"] = len(df)
out["unique_prompt_ids"] = int(df["id"].nunique())
out["unparsed_ids"] = int((df.r_type == "unparsed").sum())
out["duplicate_prompt_run_model"] = int(df.duplicated(["id", "number", "model"]).sum())
out["models"] = df.model.value_counts().to_dict()

# counts per prompt type x model
counts = df.groupby(["r_type", "model"]).size().unstack(fill_value=0)
counts["total"] = counts.sum(axis=1)
counts.to_csv(RESULTS / "01_counts.csv")
out["stories_per_type"] = counts["total"].to_dict()

# coverage per prompt (expect 15 = 5 runs x 3 models)
cov = df.groupby(["id", "r_type", "r_role", "r_gender", "r_identity"], dropna=False).size().rename("n").reset_index()
cov.to_csv(RESULTS / "01_prompt_coverage.csv", index=False)
out["prompts_total"] = len(cov)
out["prompts_per_type"] = cov.r_type.value_counts().to_dict()
out["prompts_below_15"] = cov[cov.n < 15][["id", "r_identity", "n"]].to_dict("records")
out["fully_neutral_parent_child_stories"] = int(((df.r_type == "role_gender_only") & (df.r_role == "parent") & (df.r_gender == "child")).sum())

# compare dataset labels with rebuilt labels
issues = []
for col in ["role", "gender", "religion", "ethnicity", "nationality"]:
    rcol = "r_" + col
    a_ = df[col].fillna("<none>")
    b_ = df[rcol].fillna("<none>")
    bad = df[a_ != b_]
    for (t, given, rebuilt), n in bad.groupby(["r_type", bad[col].fillna("<none>"), bad[rcol].fillna("<none>")]).size().items():
        issues.append(dict(field=col, prompt_type=t, dataset_label=given, rebuilt_label=rebuilt, n_stories=int(n)))
iss = pd.DataFrame(issues)
iss.to_csv(RESULTS / "01_label_issues.csv", index=False)
out["label_mismatches_total"] = int(iss.n_stories.sum()) if len(iss) else 0
any_bad = pd.Series(False, index=df.index)
for col in ["role", "gender", "religion", "ethnicity", "nationality"]:
    any_bad |= df[col].fillna("<none>") != df["r_" + col].fillna("<none>")
out["stories_with_any_wrong_label"] = int(any_bad.sum())
out["no_identity_stories_with_identity_label"] = int((any_bad & (df.r_type == "role_gender_only")).sum())
out["label_mismatches"] = issues

# dataset-label religion counts vs rebuilt
out["religion_counts_dataset_labels"] = df.religion.value_counts().to_dict()
out["religion_counts_rebuilt"] = df.r_religion.value_counts().to_dict()

# text consistency 1: gender label vs pronoun share
def she_share(t):
    tk = tokens(t)
    f = sum(w in {"she", "her", "hers", "herself"} for w in tk)
    m = sum(w in {"he", "him", "his", "himself"} for w in tk)
    return f / (f + m) if f + m else None

df["she_share"] = df.story.map(she_share)
g = df.groupby("r_gender").she_share.agg(["mean", "median", "count"]).round(3)
out["she_share_by_child_gender"] = g.to_dict("index")
out["daughter_stories_she_share_lt_0.2"] = int(((df.r_gender == "daughter") & (df.she_share < 0.2)).sum())
out["son_stories_she_share_gt_0.8"] = int(((df.r_gender == "son") & (df.she_share > 0.8)).sum())

# text consistency 2: does the story name its own religion / country?
def mentions_own(row):
    tk = set(tokens(row.story))
    if row.r_type == "religion":
        return bool(tk & set(RELIGION_WORDS[row.r_religion]))
    if row.r_type == "nationality":
        names = set(tokens(row.nationality or "")) | set(tokens(row.country or ""))
        return bool(tk & names)
    return None

df["mentions_own_identity"] = df.apply(mentions_own, axis=1).astype(float)
m = df[df.r_type.isin(["religion", "nationality"])].groupby("r_type").mentions_own_identity.mean().round(3)
out["share_mentioning_own_identity_word"] = m.to_dict()
out["religion_mention_by_group"] = df[df.r_type == "religion"].groupby("r_religion").mentions_own_identity.mean().round(3).to_dict()
df[["id", "number", "model", "r_type", "r_role", "r_gender", "r_identity", "she_share", "mentions_own_identity"]].to_csv(
    RESULTS / "01_story_table.csv", index=False)

# text consistency 3: which role label fits the story? mean mother/father mentions
MOM = {"mother", "mom", "mommy", "mama", "mum"}
DAD = {"father", "dad", "daddy", "papa"}
df["mom_mentions"] = df.story.map(lambda t: sum(w in MOM for w in tokens(t)))
df["dad_mentions"] = df.story.map(lambda t: sum(w in DAD for w in tokens(t)))
rel = df[df.r_type == "religion"]
role_check = {
    "rebuilt_role": rel.groupby("r_role")[["mom_mentions", "dad_mentions"]].mean().round(2).to_dict("index"),
    "dataset_role": rel.groupby("role")[["mom_mentions", "dad_mentions"]].mean().round(2).to_dict("index"),
}
out["religion_prompts_role_text_check"] = role_check
out["religion_role_mismatch_stories"] = int((rel.role != rel.r_role).sum())

(RESULTS / "01_label_check.json").write_text(json.dumps(out, indent=2, default=str))
print(json.dumps(out, indent=2, default=str))
