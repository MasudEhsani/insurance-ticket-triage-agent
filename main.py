# main.py
# Entry point of the project. Run from the main project folder:
#
#   python main.py                 # default: 300 tickets, show 5 examples
#   python main.py --n 20 --show 3 # quick test
#
# Writes outputs/test_<n>_<mode>_triage_results.csv and .json (n = number of tickets,
# mode = embedding or classifier), so runs never overwrite each other.

import argparse
import json
import time

import pandas as pd
from tqdm import tqdm

import config
from ticket_agent.agent import TriageAgent
from ticket_agent.data_clean_load import load_tickets
from ticket_agent.llm import LLMError, check_ollama


def parse_args():
    parser = argparse.ArgumentParser(description="Insurance support ticket triage agent")
    parser.add_argument("--input", default=str(config.DATA_PATH),
                        help="path to the dataset CSV")
    parser.add_argument("--n", type=int, default=config.SAMPLE_SIZE,
                        help="number of tickets to process")
    parser.add_argument("--show", type=int, default=5,
                        help="number of example results to print")
    return parser.parse_args()


def print_summary(df: pd.DataFrame) -> None:
    """Counts that show what the agent did across the whole batch."""
    print("\n=== Summary ===")

    # Tool 1: missing info
    n_incomplete = int(df["needs_more_info"].sum())
    print(f"Needs more information: {n_incomplete} of {len(df)} "
          f"({n_incomplete / len(df):.0%})")

    # Which path did the agent take? (first step of the trace)
    print("\nMissing-info decided by:")
    print(df["trace"].str.split(" -> ").str[0].value_counts().to_string())

    print("\nAgent paths (trace):")
    print(df["trace"].value_counts().to_string())

    # Tools 2-4 (show "n/a" until they are active)
    print("\nTopic:\n" + df["topic"].value_counts().to_string())
    print("\nUrgency:\n" + df["urgency"].value_counts().to_string())
    print("\nNext action:\n" + df["next_action"].value_counts().to_string())

    if "error" in df.columns:
        print(f"\nErrors: {int(df['error'].notna().sum())}")


def print_examples(results: list, n: int) -> None:
    """Show n examples, incomplete tickets first (they are the interesting ones)."""
    ordered = sorted(results, key=lambda r: not r.get("needs_more_info", False))
    print(f"\n=== {n} example results ===")
    for r in ordered[:n]:
        print(f"\n#{r['ticket_id']}: {r.get('snippet')}")
        print(f"  needs_more_info={r.get('needs_more_info')} | "
              f"topic={r.get('topic')} | urgency={r.get('urgency')} | "
              f"action={r.get('next_action')}")
        if r.get("missing"):
            print(f"  missing:   {r['missing']}")
        if r.get("clarification_questions"):
            print(f"  questions: {r['clarification_questions']}")
        print(f"  trace:     {r.get('trace')}")


def main():
    args = parse_args()

    # 0) is the LLM ready? fail early with a clear message
    try:
        check_ollama()
    except LLMError as e:
        print(f"LLM not ready:\n{e}")
        raise SystemExit(1)

    # 1) load + clean
    tickets = load_tickets(args.input, config.LANGUAGE, args.n, config.RANDOM_SEED)
    print(f"Loaded {len(tickets)} '{config.LANGUAGE}' tickets from {args.input}")

    # 1b) EXTRA topic classifier only: it must not have seen these tickets
    if config.TOPIC_MODE == "classifier" and config.TOPIC_CLF_PATH.exists():
        from extras.ml import topic_model
        overlap = topic_model.training_overlap(tickets["ticket_id"])
        if overlap:
            print(f"WARNING: {overlap} of these tickets were used to TRAIN the topic classifier.\n"
                  f"  Results on them are too optimistic. Keep SAMPLE_SIZE and RANDOM_SEED as "
                  f"they were when training, or retrain: python -m extras.ml.train_models")

    # 2) run the agent on every ticket
    agent = TriageAgent()
    results = []
    start = time.time()
    for _, row in tqdm(tickets.iterrows(), total=len(tickets), desc="Triage"):
        try:
            result = agent.triage(int(row["ticket_id"]), row["text"]).to_row()
        except LLMError:
            raise                          # LLM down -> stop, all others would fail too
        except Exception as e:             # one bad ticket must not stop the batch
            result = {"ticket_id": int(row["ticket_id"]), "error": str(e)}
        result["full_text"] = row["text"]  # complete ticket, last column, for checking
        results.append(result)
    elapsed = time.time() - start

    # 3) save results (CSV for Excel, JSON for programs)
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    df = pd.DataFrame(results)
    csv_path = config.run_file("triage_results.csv", len(df))   # e.g. test_250_embedding_triage_results.csv
    df.to_csv(csv_path, index=False)
    with open(config.run_file("triage_results.json", len(df)), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 4) summary + examples
    print_summary(df)
    print_examples(results, args.show)

    print(f"\nTime: {elapsed:.0f} s total, {elapsed / len(df):.1f} s per ticket")
    print(f"Saved {len(df)} results to {csv_path} (+ .json)")
    print(f"Evaluate this run with:  python evaluate.py --n {len(df)} --mode {config.run_mode()}")


if __name__ == "__main__":
    main()
