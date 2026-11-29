# Insurance Support Ticket Triage Agent

A small, fully local **agentic workflow** that reads customer support tickets and decides, for each ticket:

- **Topic:** Policy / Contract, Claims / Damage, Billing / Payment, Technical / Online Access, Product / Service Information, Other
- **Urgency:** Low, Medium, High
- **Missing information:** is the ticket too vague? If so, what is missing and which questions to ask the customer
- **Next action:** FAQ / self-service link, create a claim, billing team, technical support, policy/contract team, escalate to a supervisor, or request more information

It combines a local LLM ([Ollama](https://ollama.com), `qwen2.5:7b`), a trained topic classifier (scikit-learn), sentence embeddings and a few transparent business rules. Everything runs on your own machine: no paid services, no API keys.

---

## Deliverables: where to find what

| What | Where |
|---|---|
| **Triage results, 250 tickets, two runs** | `outputs/test_250_embedding_triage_results.csv` (default method) and `outputs/test_250_classifier_triage_results.csv`, each also as `.json` |
| **Technical document (A–F, 4 pages)** | `docs/technical_report.pdf` (Markdown: `docs/technical_report.md`) |
| Evaluation reports | `outputs/test_250_<embedding or classifier>_evaluation_report.pdf` (text version: `.txt`) |
| Manual reviews (the same 30 tickets in both runs) | `outputs/test_250_<embedding or classifier>_manual_review_sample.csv` |
| Data and ML analysis (which labels can be learned, the topic classifier) | `outputs/ml_analysis_report.pdf` |
| Trained topic classifier (ready to use) | `models/topic_clf.joblib` |

---

## Project layout

```
.
├── main.py                  run the agent on a batch of tickets
├── evaluate.py              evaluation report (PDF + text) and manual review sample
├── config.py                all settings
├── report_pdf.py            shared PDF helpers
├── setup.sh                 one-time setup
├── requirements.txt
├── prompts/                 LLM prompts (topic, urgency)
├── ticket_agent/            THE AGENT
│   ├── data_clean_load.py      loading, cleaning, sampling
│   ├── llm.py                  every LLM call: JSON, validation, retries, cache
│   ├── embeddings.py           sentence-embedding model
│   ├── agent.py                the orchestrator (decides which tools run)
│   └── tools/                  missing_info · topic · urgency · router
├── analysis/                SUPPORTING ANALYSIS (explains decisions, does not change the agent)
├── extras/                  OPTIONAL: classifier training, prompt optimisation, shared data splits
├── models/                  trained topic classifier + training report
├── outputs/                 results and reports
├── docs/                    technical document
└── data/                    the Kaggle CSV (not included, see Dataset)
```

---

## Quick start

Python 3.9 or newer, Linux or macOS (Windows: see the manual setup).

```bash
# 1. install Ollama from https://ollama.com, then:
bash setup.sh                                 # venv, packages, LLM download, data check
# 2. download the dataset from Kaggle (see "Dataset") into data/
# 3. run the agent
source .Agent_assignement/bin/activate
python -m ticket_agent.llm                    # check: Ollama is running and answers
python main.py --n 20 --show 5                # quick test on 20 tickets
python main.py --n 250                        # the delivered run (about 1.5–2 hours on CPU)
python evaluate.py                            # evaluation report of the newest run (PDF)
```

**No training is needed.** The default topic method (embeddings) needs no training, and the trained topic classifier is included for the alternative method.

**Always run every command from the main project folder.** The scripts in subfolders are started as modules (`python -m analysis.explore_data`), not as files.

---

## 1. Setup

### Requirements

- **Python 3.9+**.
- **[Ollama](https://ollama.com)** with the model `qwen2.5:7b`: about 4.7 GB download, about 8 GB RAM.
- **Optional GPU.** Without one, everything runs on the CPU, just slower.
- **Disk space:** about 2 GB for the Python packages (with CPU-only PyTorch) and 5 GB for the LLM.

### Option A: setup script (Linux / macOS)

```bash
bash setup.sh
```

The script:
1. creates the virtual environment `.Agent_assignement`;
2. installs CPU-only PyTorch if there is no NVIDIA GPU (much smaller), then everything in `requirements.txt`;
3. downloads the LLM (`ollama pull qwen2.5:7b`) if Ollama is installed;
4. creates `data/` if needed and checks whether the dataset is there.

### Option B: manual setup (all systems)

```bash
python3 -m venv .Agent_assignement
mkdir -p data                                      # folder for the Kaggle CSV
source .Agent_assignement/bin/activate             # Windows: .Agent_assignement\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # only without an NVIDIA GPU, before the next line
pip install -r requirements.txt
ollama pull qwen2.5:7b
```

### Dataset

The dataset is not included in this repository. Download it from Kaggle: [Multilingual Customer Support Tickets](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets).

- **In the browser:** click *Download*, unzip, and copy **`aa_dataset-tickets-multi-lang-5-2-50-version.csv`** into `data/`.
- **With the Kaggle CLI** (needs a Kaggle API token in `~/.kaggle/kaggle.json`):
  ```bash
  pip install kaggle
  kaggle datasets download -d tobiasbueck/multilingual-customer-support-tickets -p data --unzip
  ```

Only this one file is used. The other CSV files in the download are older or overlapping versions of the same data.

### Check the installation

```bash
python -m ticket_agent.llm          # Ollama reachable, model installed, one test question
```

---

## 2. Configuration

All settings are in **`config.py`**. No environment variables or API keys are needed.

| Setting | Default | Meaning |
|---|---|---|
| `DATA_PATH` | `data/aa_dataset-...-5-2-50-version.csv` | dataset file (can also be given with `--input`) |
| `SAMPLE_SIZE` | `300` | tickets per run (can also be given with `--n`) |
| `RUN_PREFIX` | `"test_{n}_{mode}_"` | prefix of a run's output files; `{n}` = number of tickets, `{mode}` = `embedding` or `classifier` |
| `LANGUAGE`, `RANDOM_SEED` | `"en"`, `42` | English tickets only; same seed → same sample |
| `LLM_MODEL` | `"qwen2.5:7b"` | Ollama model; on a weak laptop e.g. `"qwen2.5:1.5b"` |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | sentence-embedding model (downloaded automatically on first use) |
| `TOPIC_MODE` | `"embeddings"` | `"embeddings"` = zero-shot similarity to topic descriptions, no training; `"classifier"` = the trained model `models/topic_clf.joblib` |
| `TOPIC_CLF_CONFIDENCE` | `0.70` | classifier probability needed to skip the LLM |
| `TOPIC_PROMPT` | `"base"` | `"optimized"` uses `prompts/topic_optimized.txt` (see extras) |
| `URGENCY_SAFETY_NET` | `True` | keywords may raise urgency, never lower it |
| `MIN_WORDS` | `6` | shorter tickets → "needs more information" without an LLM call |
| `LLM_CACHE` | `True` | stores LLM answers in `cache/`, so reruns are reproducible and interrupted runs resume |

Ollama is expected at `http://localhost:11434`. If it runs elsewhere, set the environment variable `OLLAMA_HOST` (standard Ollama setting).

---

## 3. Running the agent

```bash
python main.py                      # SAMPLE_SIZE tickets (default 300)
python main.py --n 250 --show 5     # 250 tickets, print 5 examples
python main.py --input other.csv    # another CSV with the same columns
```

The run:
1. loads the dataset;
2. filters English tickets, cleans them, and draws a sample stratified by queue (section 6);
3. runs the agent on each ticket, with a progress bar;
4. prints a summary and examples;
5. writes `outputs/test_<n>_<mode>_triage_results.csv` and `.json`. Here `<n>` is the number of tickets and `<mode>` is the topic method (`embedding` or `classifier`).

Each run gets its own files, so a quick test (`test_10_embedding_...`) never overwrites the delivered runs (`test_250_..._`). The prefix is set by `RUN_PREFIX` in `config.py`.

**Runtime:** on a CPU, an LLM call takes about 12 s, and the agent makes 2.2–2.5 calls per ticket. The two delivered runs took about 20 s (embeddings) and 30 s (classifier) per ticket; the embedding run came second and reused cached LLM answers, so these times are not directly comparable. A GPU is much faster. If a run is interrupted, start it again: the cached answers make the finished tickets instant.

### Output columns

| Column | Content |
|---|---|
| `ticket_id` | row number in the original CSV |
| `snippet` / `full_text` | short start of the ticket / the complete cleaned text |
| `topic`, `urgency`, `next_action` | the triage decisions |
| `needs_more_info`, `missing`, `clarification_questions` | result of the missing-information check |
| `topic_confidence` | how sure the agent is about the topic (0–1) |
| `notes` | short reasons from each step and the routing rule that fired |
| `trace` | the path through the tools, e.g. `missing_info(llm) -> topic(classifier->llm) -> urgency(llm) -> router(rules)` |

---

## 4. Topic method: embeddings (default) or the trained classifier

Both methods give a cheap first guess for the topic; when it is unsure, the LLM chooses between the top two topics.

- **Embeddings (default, `TOPIC_MODE = "embeddings"`):** compare the ticket with a short description of each topic. They need no training.
- **Classifier (`TOPIC_MODE = "classifier"`):** TF-IDF + logistic regression, trained on the topics derived from the dataset. `models/topic_clf.joblib` is included, so switching it on needs nothing else.

On the same 250 tickets, both methods scored the same in the manual review (topic 28/30). The classifier decides more topics without the LLM (84% vs. 60%).

**Retrain it** (about 4 minutes on CPU, no LLM calls):

```bash
python -m extras.ml.train_models      # writes models/topic_clf.joblib and models/training_report.json
python -m extras.ml.ml_analysis       # writes outputs/ml_analysis_report.pdf
```

Retrain after changing the topic list in `config.py`, or if the saved model does not load (e.g. a very different scikit-learn version). If the model is missing or was trained for other topics, the agent prints a note and uses the embedding method instead.

**Where the training labels come from.** The dataset has no topic labels. A documented rule (`analysis/topic_rule.py`) derives one topic per ticket from the dataset's own `type` and `tags` columns, for example *Request* → *Product / Service Information*, or billing tags → *Billing / Payment*. No ticket is labelled by hand and the CSV is not changed. The classifier (TF-IDF + logistic regression) learns these topics from the **text**, so it works on new tickets, which have no type or tags.

**How training is kept honest.**
- 72% of the tickets have a near-paraphrase. Paraphrase groups are never split between training and test.
- The evaluation sample (300 tickets, which every `main.py` run with up to 300 tickets draws from), the TEST, DEV and VAL sets, and **all their paraphrases** are excluded from training (`extras/splits.py`). That leaves 15,010 training tickets.
- **Where to check it:**
  - `models/topic_splits.json` lists the held-out ticket ids (`eval_sample`, `test`, `dev`, `val`) and the `training_pool`.
  - `models/topic_clf.joblib` stores the ids it was trained on (`trained_ids`).
  - `evaluate.py` repeats the check for every run (section "Separation from classifier training"). For the delivered runs: 0 of 250 tickets in training, 0 with a paraphrase there.
- **Result on 120 held-out tickets:** 81.7% accuracy, macro-F1 0.81. On the 75% of tickets where the classifier is confident (p ≥ 0.7), it is 92% accurate; the rest goes to the LLM.

---

## 5. Evaluation and manual review

```bash
python evaluate.py                              # the newest run in outputs/
python evaluate.py --n 250 --mode embedding     # outputs/test_250_embedding_triage_results.csv
python evaluate.py --n 250 --mode classifier    # outputs/test_250_classifier_triage_results.csv
```

This reads `outputs/test_<n>_<mode>_triage_results.csv` and writes `outputs/test_<n>_<mode>_evaluation_report.pdf` and `.txt`. They contain:
- **Agent behaviour:** which tools decided, the number of LLM calls, escalations, needs-more-info cases.
- **Topic vs. the rule topic** from type + tags.
- **Urgency vs. the dataset priority.** These labels are noisy, so this is only a rough reference.
- **Manual review results** and example decisions.

**Manual review.**
1. The first evaluation of a run creates `outputs/test_<n>_<mode>_manual_review_sample.csv` with 30 random tickets. Each run has its own review file. Runs of the same size get the same 30 tickets, so methods can be compared ticket by ticket.
2. Fill in the columns `missing_info_ok`, `topic_ok`, `urgency_ok`, `action_ok` with **`y` / `n`**. Check marks also work: `✓` / `✗`, `yes` / `no`, `1` / `0`. Add comments in `comment`.
3. Run `evaluate.py --n <n> --mode <mode>` again: your answers are kept and appear in the PDF.

**Result of the delivered runs (the same 30 tickets reviewed in both):** topic 28/30, next action 29/30, urgency 29/30, missing-info decision 28/30, identical for both topic methods.

---

## 6. Data and preprocessing

**What is used.**
- **Dataset:** only `aa_dataset-tickets-multi-lang-5-2-50-version.csv`, the newest version: 28,587 tickets, 16,338 of them English.
- **Language:** English only, so prompts, evaluation and manual review stay reliable.
- **Input:** `subject` + `body`, the only fields a new real ticket has.
- **Labels, never input:** `type`, `tags`, `priority` and `queue`. They are used for evaluation and for the topic rule.
- **Never used:** `answer`, because it would leak the solution.

**Cleaning** (`ticket_agent/data_clean_load.py`). Each step fixes something found with `python -m analysis.explore_data`:

| Step | Why |
|---|---|
| keep `language == "en"` | one language for prompts and review |
| subject + body joined; body alone if there is no subject | 16% of tickets have no subject |
| literal `\n` and `<br>` replaced with a space; whitespace collapsed | formatting leftovers in 740 and 1,105 tickets |
| placeholders such as `<acc_num>` and `<tel_num>` **kept** | "the customer gave an account number" matters for the missing-info check |
| empty texts and exact duplicates removed | no empty or repeated work |
| sample stratified by `queue`, seed 42 | all kinds of tickets in a small batch, same sample every run |

Light cleaning is enough, because the LLM and the embedding model handle raw text well.

---

## 7. How the agent works

```
ticket text
   │
   ▼
1. Missing info ── fewer than 6 words? ──► stop early: "Request more information" + questions
   │               otherwise the LLM judges whether the problem is clear enough
   ▼
2. Topic ── trained classifier (fallback: embeddings)
   │          confident (p ≥ 0.7)? ──► use it (no LLM call)
   │          unsure?               ──► the LLM chooses between the top two topics
   ▼
3. Urgency ── the LLM rates Low / Medium / High; a keyword safety net may only RAISE it
   ▼
4. Next action ── business rules (topic + urgency → team);
   │              high urgency + unsure topic → supervisor; LLM only for "Other" with Medium/High urgency
   ▼
topic, urgency, next action, notes, trace
```

| Step | Model-based (main method) | Rules (complement only) |
|---|---|---|
| Missing info | LLM | very short tickets skip the LLM |
| Topic | trained classifier + LLM when unsure (embeddings as fallback) | – |
| Urgency | LLM | keywords can only raise urgency |
| Next action | LLM for "Other" with Medium/High urgency | topic + urgency → action |

**Robust LLM calls** (`ticket_agent/llm.py`):
- JSON mode, temperature 0, and a cap on answer length;
- every answer is checked against the allowed values;
- retries and safe fallbacks, so one bad answer never stops the batch;
- a cache, so reruns reproduce the same answers.

**Test a single tool:** `python -m ticket_agent.tools.missing_info`, `.topic`, `.urgency` or `.router`. Each runs a few fixed example tickets: normal, very short or vague, urgent, out of scope, and keyword traps.

---

## 8. Supporting analysis and extras (optional)

None of these are needed to run the agent; they explain and back up the design decisions.

| Command | What it does | Output | Time |
|---|---|---|---|
| `python -m analysis.explore_data` | raw data: languages, missing subjects, formatting leftovers | console | seconds |
| `python -m analysis.label_quality` | are the priority labels reliable? (no: noisy) | console | ~1 min |
| `python -m analysis.topic_rule` | the type + tags → topic rule, its distribution and agreement with the manual review | console | seconds |
| `python -m analysis.calibrate_topic` | chooses the embedding gap threshold | `outputs/topic_calibration.csv` | ~1 min, no LLM |
| `python -m extras.ml.train_models` | learnability of all labels + trains the topic classifier | `models/topic_clf.joblib`, `models/training_report.json` | ~4 min |
| `python -m extras.ml.ml_analysis` | PDF of the training results | `outputs/ml_analysis_report.pdf` | seconds |
| `python -m extras.prompt_optimization.optimize_topic_prompt` | a second LLM rewrites the topic prompt (DEV/VAL sets) | `prompts/topic_optimized.txt` | LLM, ~1–1.5 h, resumable |
| `python -m extras.prompt_optimization.compare_topic` | embeddings vs. classifier vs. LLM vs. optimised LLM on the TEST set | `outputs/topic_comparison_report.pdf` | LLM, ~1 h |

To use the optimised prompt in the agent, run the optimiser first, then set `TOPIC_PROMPT = "optimized"`. It did not significantly improve the LLM in the tests, so `"base"` stays the default.

---

## 9. Results in brief

These are the results of the two delivered runs on the same 250 tickets. Details are in `docs/technical_report.pdf`.

| | Embeddings + LLM (default) | Classifier + LLM |
|---|---|---|
| Manual review, same 30 tickets: topic / action / urgency / missing info | 28 / 29 / 29 / 28 | 28 / 29 / 29 / 28 |
| Errors | 0 | 0 |
| Topic decided without the LLM | 60% | 84% |
| LLM calls per ticket | 2.5 | 2.2 |
| Measured time per ticket (not like-for-like, see section 3) | ~20 s | ~30 s |
| Topic agrees with the rule topic (baseline 66%) | 70% | 86% |

- **The classifier on its own test set:** 81.7% accuracy on 120 held-out tickets.
- **Agreement is not correctness:** the classifier agrees more with the rule topic because it was trained to copy it. In the manual review, both methods score the same.
- **Why priority is not a target:** it can't be learned reliably from the text (~43% on new tickets, against a 40% baseline). Urgency therefore stays an LLM decision with a keyword safety net, and no urgency model is trained.

## Limitations

- **Data:** IT support tickets interpreted as insurance tickets; synthetic, with many paraphrases; no true topic or urgency labels.
- **Topic reference:** the topics are derived by a tag-based rule, so tickets with missing tags can be mislabelled. The LLM catches some of these.
- **Language:** English only, although German is 43% of the data.
- **Speed:** a 7B model on a CPU needs about 1.5–2 hours for 250 tickets.
- **Speed comparison:** the two methods have not been timed under equal conditions (an empty cache for both).

## Models and licenses

| Component | License |
|---|---|
| Ollama | MIT |
| Qwen2.5-7B (`qwen2.5:7b`) | Apache 2.0 |
| all-MiniLM-L6-v2 | Apache 2.0 |
| pandas, scikit-learn, sentence-transformers, matplotlib, reportlab, tqdm | BSD / Apache 2.0 / MIT |
