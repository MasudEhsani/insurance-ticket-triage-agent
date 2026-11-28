# analysis/explore_data.py
#  look at the raw data BEFORE cleaning it.
# Run from the main project folder:   python -m analysis.explore_data

import re
from collections import Counter

import pandas as pd

import config

pd.set_option("display.max_colwidth", 200)


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ------------------------------------------------------------------------
# 1. Overview: size and columns
# ------------------------------------------------------------------------
df = pd.read_csv(config.DATA_PATH)

section("1. Overview")
print(f"File:    {config.DATA_PATH.name}")
print(f"Rows:    {len(df):,}")
print(f"Columns: {list(df.columns)}")

section("2. Languages")
print(df["language"].value_counts().to_string())

# From here on: only the language we use
en = df[df["language"] == config.LANGUAGE].copy()
print(f"\n-> Working with {len(en):,} '{config.LANGUAGE}' tickets")

# ---------------------------------------------------------------------------
# 3. Missing values: which fields can be empty?
# ---------------------------------------------------------------------------
section("3. Missing values (English)")
print(en[["subject", "body", "answer", "queue", "priority", "type"]].isna().sum().to_string())
print(f"\n-> Empty subject in {en['subject'].isna().mean():.0%} of tickets "
      "-> the agent must also work with body only")

# ---------------------------------------------------------------------------
# 4. Text length: do we need to shorten long tickets? Are some too short?
# ---------------------------------------------------------------------------
section("4. Body length in words")
words = en["body"].fillna("").str.split().str.len()
print(words.describe().round(1).to_string())
short = en[words < 15]
print(f"\n-> {len(short):,} tickets have fewer than 15 words. Examples:")
for body in short["body"].sample(6, random_state=1):
    print(f"   {body!r}")

# ---------------------------------------------------------------------------
# 5. Things in angle brackets: HTML tags or placeholders?
# ---------------------------------------------------------------------------
section("5. Everything written as <...> in the bodies")
found = []
for body in en["body"].dropna():
    found.extend(re.findall(r"<[^>]{1,30}>", body))
for tag, count in Counter(found).most_common(15):
    print(f"{count:6}  {tag}")

print("\nExample ticket with <tel_num>:")
example = en[en["body"].str.contains("<tel_num>", regex=False, na=False)]["body"].iloc[0]
i = example.index("<tel_num>")
print(f"   ...{example[max(0, i - 100): i + 30]}...")

# ---------------------------------------------------------------------------
# 6. Other formatting problems
# ---------------------------------------------------------------------------
section("6. Formatting problems")
body = en["body"].fillna("")
BACKSLASH_N = "\\" + "n"                     # the two characters  \  and  n
print(f"Literal '\\n' text (backslash + n): {body.str.contains(BACKSLASH_N, regex=False).sum():,}")
print(f"Real line breaks:                 {body.str.contains(chr(10), regex=False).sum():,}")
print(f"HTML entities like &amp;:          {body.str.contains(r'&[a-z]+;', regex=True).sum():,}")
glued = body.apply(lambda t: max((len(w) for w in t.split()), default=0) > 30)
print(f"Words glued together (>30 chars): {glued.sum():,}")
print(f"Duplicate bodies:                 {body.duplicated().sum():,}")

# ---------------------------------------------------------------------------
# 7. Labels already in the data (used ONLY for evaluation, never as input)
# ---------------------------------------------------------------------------
section("7. Existing labels (evaluation only)")
print("Priority:\n" + en["priority"].value_counts().to_string())
print("\nQueue:\n" + en["queue"].value_counts().to_string())
print("\nType:\n" + en["type"].value_counts().to_string())

# ---------------------------------------------------------------------------
# 8. Is this really insurance data?
# ---------------------------------------------------------------------------
section("8. Insurance vs. IT keywords (how many bodies mention them)")
for word in ["claim", "insurance", "policy", "accident", "damage",
             "invoice", "refund", "payment", "password", "login", "outage"]:
    n = body.str.contains(rf"\b{word}", case=False, regex=True).sum()
    print(f"{word:12} {n:6,}")
print("\n-> Mostly IT-support content: topics must be interpreted for insurance")

# ---------------------------------------------------------------------------
# 9. A few random tickets to read with your own eyes
# ---------------------------------------------------------------------------
section("9. Random examples")
for _, row in en.sample(3, random_state=7).iterrows():
    print(f"\n[{row['queue']} | {row['priority']}]")
    print(f"Subject: {row['subject']}")
    print(f"Body:    {str(row['body'])[:300]}")
