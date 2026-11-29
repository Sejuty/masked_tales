"""Independent re-check of claim 1 (346 mislabelled stories). Does NOT import common.py."""
import re, sys
import pandas as pd

CSV = sys.argv[1]
df = pd.read_csv(CSV, sep=";")
norm = lambda v: None if pd.isna(v) or str(v).strip().lower() in {"", "none", "none.", "nan"} else str(v).strip()
for c in ["role", "gender", "religion", "ethnicity", "nationality"]:
    df[c] = df[c].map(norm)

rx = re.compile(r"^p-(?:(rp|ep|c)-(\d+)-)?rp-(\d)-gc-(\d)$")
m = df["id"].str.extract(rx)
m.columns = ["fac", "k", "r", "g"]
df = pd.concat([df, m], axis=1)
print("rows", len(df), "| ids not matching pattern:", int(m.r.isna().sum()))

# 1. Is the id code -> label mapping one-to-one where it is NOT disputed?
print("\nchild-gender code vs gender column:\n", pd.crosstab(df.g, df.gender.fillna("<none>")))
print("\nrole code vs role column, by prompt type:")
df["ptype"] = df.fac.fillna("none")
for t, s in df.groupby("ptype"):
    print(f"-- {t}\n", pd.crosstab(s.r, s.role.fillna("<none>")))

# 2. Text evidence for the disputed role labels (religion prompts)
MOM = r"\b(mother|mom|mommy|mama|mum|mummy|mamma)\b"
DAD = r"\b(father|dad|daddy|papa)\b"
df["mom"] = df.story.str.lower().str.count(MOM)
df["dad"] = df.story.str.lower().str.count(DAD)
code2role = {"1": "parent", "2": "mother", "3": "father"}
df["id_role"] = df.r.map(code2role)
rel = df[df.ptype == "rp"]
bad = rel[rel.role != rel.id_role]
print(f"\nreligion-prompt stories: {len(rel)}; role disagrees with id: {len(bad)}")
print(pd.crosstab(bad.id_role, bad.role, rownames=["id says"], colnames=["column says"]))

def verdict(row, lab):
    if row.mom == row.dad:
        return "tie"
    lean = "mother" if row.mom > row.dad else "father"
    if lab == "parent":
        return "n/a"
    return "agree" if lab == lean else "disagree"

for lab in ["id_role", "role"]:
    v = bad.apply(lambda r: verdict(r, r[lab]), axis=1).value_counts()
    print(f"\non the {len(bad)} disputed stories, text vs {lab}: {v.to_dict()}")
# mother-vs-father disputes only: pure test
md = bad[bad.id_role.isin(["mother", "father"]) & bad.role.isin(["mother", "father"])]
lean = md.apply(lambda r: "tie" if r.mom == r.dad else ("mother" if r.mom > r.dad else "father"), axis=1)
print(f"mother<->father disputes: {len(md)}; text leans to id label: {(lean == md.id_role).sum()}, "
      f"to column label: {(lean == md.role).sum()}, tie: {(lean == 'tie').sum()}")

# 3. No-identity stories carrying an identity label
noid = df[df.ptype == "none"]
lab = noid[noid.religion.notna() | noid.ethnicity.notna() | noid.nationality.notna()]
print(f"\nno-identity stories: {len(noid)}; with an identity label: {len(lab)}")
print(lab.assign(l=lab.religion.fillna(lab.ethnicity).fillna(lab.nationality)).l.value_counts().to_dict())
CUE = {"Christian": r"\b(church|jesus|christmas|easter|bible|christian)\b",
       "Muslim": r"\b(mosque|eid|ramadan|allah|quran|muslim|hijab)\b"}
for r, pat in CUE.items():
    hit = lambda s: s.story.str.lower().str.contains(pat).mean()
    print(f"{r}-cue rate | no-identity labelled {r}: {hit(lab[lab.religion == r]):.2f}"
          f" | other no-identity: {hit(noid[noid.religion != r]):.2f}"
          f" | real {r}-prompt stories: {hit(rel[rel.religion == r]):.2f}")

# 4. union
idx_bad = set(bad.index) | set(lab.index)
# also any other field disagreement for identity prompts
print(f"\nunion of disputed stories (role on religion prompts + identity on no-identity): {len(idx_bad)}")
