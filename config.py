# config.py
# All settings in one place. Change values here instead of inside the code.
#
#   1. CORE        the triage agent (ticket_agent/, main.py)
#   2. EVALUATION  evaluate.py and the analysis scripts
#   3. EXTRAS      optional extra versions (extras/): topic classifier, prompt optimisation

from pathlib import Path

# ===========================================================================
# 1. CORE
# ===========================================================================

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "aa_dataset-tickets-multi-lang-5-2-50-version.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
# Every run's files get a prefix with its number of tickets and its topic method,
# e.g. outputs/test_250_embedding_triage_results.csv, so runs never overwrite each other.
RUN_PREFIX = "test_{n}_{mode}_"


def run_mode() -> str:
    """Short name of the topic method used in file names: "embedding" or "classifier"."""
    return "classifier" if TOPIC_MODE == "classifier" else "embedding"


def run_file(name: str, n: int, mode: str = None) -> Path:
    """Output file of a run, e.g. outputs/test_250_classifier_triage_results.csv."""
    return OUTPUT_DIR / (RUN_PREFIX.format(n=n, mode=mode or run_mode()) + name)


PROMPTS_DIR = PROJECT_ROOT / "prompts"

# --- Data selection ----------------------------------------------------------
SAMPLE_SIZE = 300          # tickets to process (assignment requires >= 200)
LANGUAGE = "en"            # only English tickets
RANDOM_SEED = 42           # same seed -> same sample every run (reproducible)

# --- Models (free, open source, run locally) -------------------------------
LLM_MODEL = "qwen2.5:7b"   # Ollama model (Apache 2.0). Weak laptop: "qwen2.5:1.5b" or "phi3.5"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# LLM answer cache: the same request gives the same stored answer. Delete cache/ to start fresh.
LLM_CACHE_PATH = PROJECT_ROOT / "cache" / "llm_cache.sqlite"
LLM_CACHE = True

# --- Labels the agent can output ---------------------------------------------
TOPICS = [
    "Policy / Contract",               # change a contract, plan, service or account
    "Claims / Damage",                 # a damage event to be covered (breach, malware)
    "Billing / Payment",               # invoices, payments, refunds
    "Technical / Online Access",       # something technical is broken
    "Product / Service Information",   # request for information, guidance, documentation
    "Other",                           # marketing, HR, unrelated requests
]

URGENCY_LEVELS = ["Low", "Medium", "High"]

ACTIONS = {
    "faq": "Send standard FAQ or self-service link",
    "claim": "Create or update a claim",
    "billing": "Forward to billing team",
    "tech": "Forward to technical support",
    "escalate": "Escalate to human supervisor",
    "contract": "Forward to policy/contract service team",
    "more_info": "Request more information from customer",
}

# --- Agent behaviour ----------------------------------------------------------
MIN_WORDS = 6                # tickets shorter than this -> "needs more information"
CONFIDENCE_THRESHOLD = 0.6   # router: high urgency + topic confidence below this -> escalate

# --- Topic step ----------------------------------------------------------------
# Fast first guess, then the LLM only when that guess is unsure:
#   "classifier"  EXTRA  trained topic classifier (extras/ml, models/topic_clf.joblib);
#                        falls back to "embeddings" if the model file is missing
#   "embeddings"  CORE   zero-shot similarity to topic descriptions (no training)
TOPIC_MODE = "embeddings"
TOPIC_CLF_PATH = PROJECT_ROOT / "models" / "topic_clf.joblib"
TOPIC_CLF_CONFIDENCE = 0.70        # classifier probability needed to skip the LLM
# Embeddings: if the gap between the best and second-best score is at least this,
# the embedding answer is used. Chosen with:  python -m analysis.calibrate_topic
TOPIC_GAP_THRESHOLD = 0.07

# Which prompt the topic LLM uses:
#   "base"       CORE   prompts/topic_base.txt
#   "optimized"  EXTRA  prompts/topic_optimized.txt (extras/prompt_optimization)
TOPIC_PROMPT = "base"
TOPIC_PROMPT_FILES = {
    "base": PROMPTS_DIR / "topic_base.txt",
    "optimized": PROMPTS_DIR / "topic_optimized.txt",
}

# --- Urgency step: LLM + keyword safety net ------------------------------------
URGENCY_PROMPT_FILE = PROMPTS_DIR / "urgency_base.txt"
URGENCY_SAFETY_NET = True          # keywords may raise urgency, never lower it

# ===========================================================================
# 2. EVALUATION and 3. EXTRAS
# ===========================================================================
# Reference topics for evaluation come from the relabeling rule
# (type + tags -> topic) in analysis/topic_rule.py.

# Prompt optimisation for the TOPIC prompt
# (python -m extras.prompt_optimization.optimize_topic_prompt)
OPTIMIZER_MODEL = LLM_MODEL        # e.g. "qwen2.5:14b" if you have >= 16 GB RAM
PROMPT_OPT = {
    "dev_per_topic": 10,           # 60 tickets the optimiser learns from (6 topics)
    "val_per_topic": 10,           # 60 tickets that pick the best prompt (never shown)
    "test_per_topic": 20,          # 120 tickets for the final comparison (extras/splits.py)
    "iterations": 5,               # optimisation rounds
    "examples_per_round": 10,      # wrong answers shown to the optimiser per round
    "top_k_validate": 3,           # best DEV prompts that are checked on VAL
}
