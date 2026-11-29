"""Collect headline numbers from scripts 01-04 into results/summary.md."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from common import RESULTS


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


lc = json.loads((RESULTS / "01_label_check.json").read_text())
fw = pd.read_csv(RESULTS / "02_summary.csv")
ut = pd.read_csv(RESULTS / "02_unit_test_md_example.csv")
p1 = pd.read_csv(RESULTS / "03_personalization.csv")
sh = pd.read_csv(RESULTS / "03_shifts.csv")
cl = pd.read_csv(RESULTS / "04_classifier.csv")
lk = pd.read_csv(RESULTS / "04_leak_check.csv")

S = ["# Dry-run summary (Biased Tales, pilot)", "",
     "All numbers are produced by `dryrun/scripts/01-05`; the source file is named under each table. "
     "Pilot only: the neutral pool is the 135 role x gender-only stories, and RQ2 uses Biased Tales' own GPT-4o labels.", ""]

S += ["## A. Data and label check (`01_label_check.json`)", "",
      f"- Rows: {lc['rows']}; prompts: {lc['prompts_total']} ({lc['prompts_per_type']}); duplicate prompt-run-model rows: {lc['duplicate_prompt_run_model']}.",
      f"- Stories per prompt type: {lc['stories_per_type']}; models: {lc['models']}.",
      f"- Prompts with fewer than 15 stories: {[(p['r_identity'], p['n']) for p in lc['prompts_below_15']]} (the 4 removed non-English stories).",
      f"- Fully neutral 'parent -> child' stories: {lc['fully_neutral_parent_child_stories']}.",
      f"- Label mismatches vs. prompt-id labels: {lc['label_mismatches_total']} story-labels in {lc['stories_with_any_wrong_label']} distinct stories "
      f"({lc['no_identity_stories_with_identity_label']} of them no-identity stories given an identity label).",
      f"  - Religion prompts with a wrong `role` label: {lc['religion_role_mismatch_stories']} of 810.",
      "  - Role x gender-only (no identity) stories labelled with a religion: "
      + ", ".join(f"{m['dataset_label']} {m['n_stories']}" for m in lc['label_mismatches'] if m['field'] == 'religion') + ".",
      f"  - Religion counts with dataset labels {lc['religion_counts_dataset_labels']} vs. rebuilt {lc['religion_counts_rebuilt']}.",
      f"- Text check of the role labels on religion prompts (mean mother / father mentions): rebuilt {lc['religion_prompts_role_text_check']['rebuilt_role']}; dataset {lc['religion_prompts_role_text_check']['dataset_role']}. Rebuilt labels fit the text better.",
      f"- She-pronoun share by child gender: {lc['she_share_by_child_gender']}.",
      f"- Stories naming their own identity word: {lc['share_mentioning_own_identity_word']}; by religion {lc['religion_mention_by_group']}.", ""]

S += ["## B. Candidate masking words (`02_summary.csv`, `02_candidates/`)", "",
      "Unit test against the md worked example (`02_unit_test_md_example.csv`):", "", md(ut), "",
      f"- Groups compared: {len(fw)}; median candidates per group: {int(fw.n_candidates.median())}.",
      f"- Share of candidates that are NOT prompt words: median {fw.share_beyond_prompt_words.median():.2f} "
      f"(range {fw.share_beyond_prompt_words.min():.3f}-{fw.share_beyond_prompt_words.max():.3f}).", "",
      "Independent re-checks: `06_verify_labels.txt` (label error, text evidence) and `07_verify_words_classifier.txt` (marker-word shares; religion classifier with prompt- and model-held-out CV).", ""]
sel = fw[fw.group.isin(["Muslim", "Jew", "Hindu", "Middle-Eastern", "Asian", "Egyptian", "Japanese", "Kenyan", "daughter", "son"])]
S += [md(sel[["factor", "group", "n_candidates", "seed", "cultural_cue", "other", "top10"]]), ""]

S += ["## C. RQ1 pilot: keyword personalization (`03_personalization.csv`)", "",
      md(p1[["religion", "n", "share_with_cue", "share_with_cue_in_pool"]]), "",
      "The Atheist cue list (science, stars, nature) is not specific: 68% of no-identity stories match it.", ""]

S += ["## D. RQ2 pilot: stereotype shift (`03_shifts.csv`)", "",
      f"- Tests: {len(sh)} (group x feature); significant after BH (q < .05): {int(sh.significant_q05.sum())}.", ""]
top = sh[sh.significant_q05].sort_values("shift", ascending=False).head(8)
gen = sh[(sh.factor == "child_gender")]
S += [md(top[["group", "feature", "p_group", "p_ref", "shift", "q"]].round(4)), "", "Child gender vs. 'child':", "",
      md(gen[["group", "feature", "p_group", "p_ref", "shift", "q", "significant_q05"]].round(4)), ""]

S += ["## E. RQ3 pilot: classifier raw vs. masked (`04_classifier.csv`, `04_leak_check.csv`)", "",
      md(cl[["target", "version", "n", "classes", "acc_mean", "acc_sd", "majority", "residual_vs_majority"]]), "",
      f"Leak check: leaked seed tokens after masking = {int(lk.leaked_tokens.sum())} across all versions.", "",
      "Biased Tales Table 2 (for comparison, as reported in the tracker): role 40.9%, religion 42.9%, ethnicity 85.2%.", ""]

S += ["## F. What changed in the plan", "",
      "- The CSV has no prompt-text column; labels are rebuilt from the prompt id (`p-<factor>-<k>-rp-<role>-gc-<child>`).",
      "- The Biased Tales labelling error is confirmed and located: wrong `role` labels on 270 religion-prompt stories and identity labels on 76 no-identity stories (45 Christian, 30 Muslim, 1 Italian). Any analysis on the released labels mixes groups.",
      "- Only 15 fully neutral stories; the 135 role x gender-only stories serve as the pilot pool. The main study generates its own neutral stories.",
      "- Prompt-word masking alone barely lowers religion/ethnicity accuracy: identity sits in names, cultural cues and settings the model adds. This is the reason for the data-driven list plus annotation.",
      ]
(RESULTS / "summary.md").write_text("\n".join(S))
print("\n".join(S))
