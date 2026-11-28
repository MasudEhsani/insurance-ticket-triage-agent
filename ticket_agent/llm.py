# ticket_agent/llm.py
# The single connection between the project and the local LLM (Ollama).
# Every tool calls ask_llm_json(); nothing else in the project talks to Ollama.
#
# Quick check that everything works (run from the main project folder):
#   python -m ticket_agent.llm

import hashlib
import json
import sqlite3

import ollama

from config import LLM_CACHE_PATH, LLM_MODEL


class LLMError(RuntimeError):
    """Raised when the LLM cannot be reached or used."""


# ---------------------------------------------------------------------------
# 1) Health check: is Ollama running and is the model downloaded?
# ---------------------------------------------------------------------------
def _installed_models() -> list[str]:
    """Names of all models pulled into Ollama, e.g. ['qwen2.5:7b']."""
    response = ollama.list()
    models = response.get("models", []) if isinstance(response, dict) else response.models
    names = []
    for m in models:
        # newer ollama versions use .model, older ones use ["name"]
        name = getattr(m, "model", None) or (m.get("name") if isinstance(m, dict) else None)
        if name:
            names.append(name)
    return names


def check_ollama(model: str = LLM_MODEL) -> None:
    """Raise LLMError with a clear fix if Ollama is not ready."""
    try:
        installed = _installed_models()
    except Exception as e:
        raise LLMError(
            "Cannot reach Ollama. Is it installed and running?\n"
            "  - Install: https://ollama.com\n"
            "  - Start it: run 'ollama serve' in another terminal "
            "(or start the Ollama app)\n"
            f"  (details: {e})"
        ) from e

    # "qwen2.5" is stored as "qwen2.5:latest", so accept both forms
    wanted = {model, f"{model}:latest"}
    if not wanted & set(installed):
        raise LLMError(
            f"Model '{model}' is not downloaded.\n"
            f"  - Run: ollama pull {model}\n"
            f"  - Installed models: {installed or 'none'}"
        )


# ---------------------------------------------------------------------------
# 2) Answer cache: same model + same prompts -> same answer, stored on disk.
#    Used for experiments (prompt optimisation, comparisons) so that reruns and
#    interrupted runs never repeat a slow LLM call.
# ---------------------------------------------------------------------------
_cache_db = None


def _cache():
    global _cache_db
    if _cache_db is None:
        LLM_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _cache_db = sqlite3.connect(LLM_CACHE_PATH)
        _cache_db.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, answer TEXT)")
    return _cache_db


def _cache_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 3) The wrapper every tool uses
# ---------------------------------------------------------------------------
def ask_llm_json(system_prompt: str, user_prompt: str, retries: int = 2,
                 model: str = None, temperature: float = 0.0,
                 num_predict: int = None, cache: bool = False) -> dict:
    """Ask the local LLM and return its answer as a Python dict.

    - format="json" makes Ollama return valid JSON
    - temperature 0 makes answers stable (same ticket -> same answer)
    - retries if the answer still cannot be parsed
    - returns {} if all attempts fail, so one bad ticket never stops the batch

    Optional (defaults keep the old behaviour):
      model        another Ollama model, e.g. the prompt optimiser
      temperature  > 0 for creative tasks (writing a new prompt)
      num_predict  maximum answer length in tokens
      cache        reuse a stored answer for exactly the same request
    """
    model = model or LLM_MODEL
    key = _cache_key(model, system_prompt, user_prompt, temperature, num_predict)
    if cache:
        row = _cache().execute("SELECT answer FROM answers WHERE key = ?", (key,)).fetchone()
        if row:
            return json.loads(row[0])

    options = {"temperature": temperature}
    if num_predict:
        options["num_predict"] = num_predict
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    for _ in range(retries + 1):
        try:
            response = ollama.chat(
                model=model,
                messages=messages,
                format="json",
                options=options,
            )
            result = json.loads(response["message"]["content"])
            if isinstance(result, dict):
                if cache:                     # only successful answers are stored
                    db = _cache()
                    db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?)",
                               (key, json.dumps(result, ensure_ascii=False)))
                    db.commit()
                return result
        except json.JSONDecodeError:
            continue                                  # broken JSON -> try again
        except ollama.ResponseError as e:             # e.g. model not found
            raise LLMError(f"Ollama error: {e}") from e
        except Exception as e:                        # e.g. Ollama stopped
            raise LLMError(f"LLM call failed: {e}") from e
    return {}


# ---------------------------------------------------------------------------
# 4) Self-test:  python -m ticket_agent.llm
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import time

    print(f"Checking Ollama and model '{LLM_MODEL}' ...")
    try:
        check_ollama()
    except LLMError as e:
        print(f"NOT READY\n{e}")
        raise SystemExit(1)
    print("OK: Ollama is running and the model is installed")

    print("\nTest question (the first call can take a while: the model is loading) ...")
    start = time.time()
    answer = ask_llm_json(
        "You classify customer support tickets. "
        'Respond ONLY with JSON: {"topic": "...", "urgency": "Low|Medium|High"}',
        "Ticket: I was charged twice for my premium this month, please refund.",
    )
    print(f"Answer:  {answer}")
    print(f"Time:    {time.time() - start:.1f} s")
    print("\nAll good" if answer else "\nGot no valid JSON - try another model")
