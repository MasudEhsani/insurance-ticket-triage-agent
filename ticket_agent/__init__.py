"""CORE: the triage agent.

Language understanding uses two model types, each behind one module:
  llm.py         every LLM call (Ollama): JSON output, retries, validation, cache
  embeddings.py  the sentence-embedding model

agent.py orchestrates the four tools in tools/. Nothing in this package needs
analysis/ or extras/ (the only optional link: TOPIC_MODE = "classifier" loads the
trained topic classifier from extras/ml, and falls back to embeddings without it).
"""
