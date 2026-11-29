# analysis/topic_rule.py
# Relabeling rule: dataset `type` + `tags` -> one of our six insurance topics.
#
# Why: the dataset has no insurance topics, and its `queue` is not learnable from
# the text. But `type` (Incident / Request / Problem / Change) and the tags ARE
# consistent and learnable (type ~78%, tags micro-F1 ~0.77 on new tickets).
# This rule combines them into a topic label - computed by code from existing
# labels, so the dataset is neither modified nor labelled by hand.
#
# Checked against the manual review of 30 tickets: the 8 information requests the
# agent wrongly called "Other" become "Product / Service Information" (6), the
# category the review asked for, or another specific topic (2).
#
# Run from the main project folder:   python -m analysis.topic_rule

import pandas as pd

import config

# Tags that point to a topic (chosen from how the tags co-occur with type and queue)
BILLING_TAGS = {"Billing", "Payment", "Refund", "Invoice"}            # 98-99% in the billing queue
DAMAGE_TAGS = {"Data Breach", "Virus"}                                # a damage event to be covered
SYSTEM_TAGS = {"Security", "Hardware", "Software", "Performance", "Network", "Software Update",
               "Maintenance", "Server", "System", "Bug", "Outage", "Disruption", "Crash"}
SALES_TAGS = {"Sales", "Product", "Lead", "Feature", "Compliance", "Data Protection",
              "Customer Support", "Documentation", "Integration", "Guidance", "Training"}
MARKETING_TAGS = {"Marketing", "Campaign", "Strategy", "Digital Marketing", "Social Media",
                  "Digital Strategy"}

BROKEN = {"Incident", "Problem"}       # something is not working
# "Change" = the customer wants something changed; "Request" = wants information


def topic_from_type_and_tags(ticket_type: str, tags) -> str:
    """The relabeling rule. First match wins."""
    tags = set(tags)
    # 1. money questions, whatever the type
    if tags & BILLING_TAGS:
        return "Billing / Payment"
    # 2. something is broken
    if ticket_type in BROKEN:
        if tags & DAMAGE_TAGS:
            return "Claims / Damage"                 # breach or malware: a damage event
        if tags & MARKETING_TAGS and not tags & SYSTEM_TAGS:
            return "Other"                           # e.g. a marketing campaign underperforms
        return "Technical / Online Access"
    # 3. the customer wants something CHANGED
    if ticket_type == "Change":
        if tags & SYSTEM_TAGS:
            return "Technical / Online Access"       # a change to an IT system
        return "Policy / Contract"                   # change of plan, service, account
    # 4. the customer wants INFORMATION (type Request)
    if tags & MARKETING_TAGS and not tags & SALES_TAGS:
        return "Other"                               # marketing request
    return "Product / Service Information"           # information, guidance, documentation


def add_rule_topic(tickets: pd.DataFrame) -> pd.DataFrame:
    """Add columns `type`, `tags` and `rule_topic` (rows matched by ticket_id)."""
    raw = pd.read_csv(config.DATA_PATH)
    rows = raw.loc[tickets["ticket_id"]]
    tag_cols = [c for c in raw.columns if c.startswith("tag_")]
    out = tickets.copy()
    out["type"] = rows["type"].to_numpy()
    out["tags"] = [{t for t in r if isinstance(t, str)} for r in rows[tag_cols].to_numpy()]
    out["rule_topic"] = [topic_from_type_and_tags(ty, tg) for ty, tg in zip(out["type"], out["tags"])]
    return out


def main():
    from ticket_agent.data_clean_load import load_tickets

    t = add_rule_topic(load_tickets(config.DATA_PATH, config.LANGUAGE, n=10**9,
                                    seed=config.RANDOM_SEED, stratify=False))
    print(f"{len(t):,} English tickets -> rule topics:")
    print(t["rule_topic"].value_counts().to_string())
    print("\nRule topic per dataset type:")
    print(pd.crosstab(t["type"], t["rule_topic"]).to_string())

    # compare with the manual review, if one exists
    reviews = sorted(config.OUTPUT_DIR.glob("*manual_review_sample.csv"),
                     key=lambda f: f.stat().st_mtime, reverse=True)   # newest first
    for path in reviews:
        if not path.exists():
            continue
        review = pd.read_csv(path, dtype=str).fillna("")
        if "topic_ok" not in review or not review["topic_ok"].str.strip().any():
            continue
        review["ticket_id"] = review["ticket_id"].astype(int)
        review = review.merge(t[["ticket_id", "rule_topic"]], on="ticket_id")
        ok = review["topic_ok"].str.strip().str[:1].isin(["✓", "✔", "y", "Y", "j", "1"])
        agree = (review.loc[ok, "rule_topic"] == review.loc[ok, "topic"]).sum()
        print(f"\nManual review ({path.name}): rule agrees with {agree} of {int(ok.sum())} "
              f"topics marked correct; for the {int((~ok).sum())} marked wrong the rule says "
              f"{review.loc[~ok, 'rule_topic'].value_counts().to_dict()}")
        break


if __name__ == "__main__":
    main()
