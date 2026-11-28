"""EXTRA VERSIONS: optional additions beyond the core agent.

  splits.py             the shared DEV / VAL / TEST sets (rule topics, twin-free)
  ml/                   learnability check + topic classifier trained on the rule topics
                        (used by the agent with TOPIC_MODE = "classifier")
  prompt_optimization/  automatic topic-prompt optimisation and the comparison
                        embeddings vs. classifier vs. LLM vs. optimised LLM

The core agent runs without anything in this folder (TOPIC_MODE falls back to
embeddings). Run from the main project folder, e.g.:  python -m extras.ml.train_models
"""
