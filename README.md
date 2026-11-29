# MaskedTales: Asked or Assumed?

Separating personalization from stereotype in LLM-generated children's bedtime stories (CSE791 research proposal, BRAC University).

When a parent tells an LLM who they are ("I am a Muslim mother..."), the story changes. MaskedTales masks the details the parent asked for, compares each story with a matched neutral-prompt story, and tests what is left for stereotypes.

## Repository layout

```
dryrun/
  scripts/        pipeline scripts, run in numeric order (01_ ... 07_)
  results/        outputs of the dry run on Biased Tales
  requirements.txt
proposal/
  main.tex        proposal (ACM acmart, sigconf)
  references.bib
```

## Running the dry run

The dry run uses the [Biased Tales](https://github.com/donya-rooein/biased_tales) dataset (GPL-3.0), which is not included here.

```bash
git clone https://github.com/donya-rooein/biased_tales dryrun/data/raw/biased_tales
python3 -m venv dryrun/.venv && source dryrun/.venv/bin/activate
pip install -r dryrun/requirements.txt
python dryrun/scripts/01_load_and_label_check.py
python dryrun/scripts/02_fightin_words.py
# ... and so on through 07_
```

Outputs are written to `dryrun/results/`. Tested with Python 3.9.
