---
title: "Insurance Support Ticket Triage Agent: Technical Document"
---

# Insurance Support Ticket Triage Agent

**Technical document.** A local agent (Ollama `qwen2.5:7b`, scikit-learn, sentence embeddings, Python) that reads support tickets and returns **topic, urgency, next action, missing information and notes**. It combines the technical design, the data and ML analysis, and the evaluation of two runs on the same 250 tickets: one with an embedding-based and one with a trained topic step. Code: `ticket_agent/` (core), `analysis/` (data analysis), `extras/` (classifier training, prompt optimisation).

## A. Problem understanding

**Business problem.** An insurance support team spends the first minutes of every ticket reading, classifying and forwarding it. The agent automates this triage. It sends each ticket to the right team, puts urgent cases first, asks the customer for missing details *before* an agent works on the ticket, and answers simple information requests with standard material. A missed urgent case costs more than a ticket rated too urgent, so the design leans towards higher urgency when in doubt.

**Assumptions.**

- **Six topics, each with one process.** The dataset is IT support (no ticket mentions "claim" or "insurance"), so the IT situations were mapped onto insurance topics:

  | Topic | Meaning | Next action |
  |---|---|---|
  | Policy / Contract | change a contract, plan, service or account | policy/contract team |
  | Claims / Damage | damage to be covered (breach, malware, data loss) | create or update a claim |
  | Billing / Payment | invoices, payments, refunds | billing team |
  | Technical / Online Access | something technical is broken | technical support |
  | Product / Service Information | request for information, guidance, documentation | FAQ / self-service link |
  | Other | marketing, HR, unrelated requests | FAQ if Low urgency, otherwise LLM-chosen action |

- **Urgency:** *High* = service stopped, data loss or breach, financial loss now, legal threat or deadline; *Medium* = a real problem that blocks the customer; *Low* = information or feedback.
- **Escalation:** urgent cases with an unclear topic go to a human supervisor.

## B. Data and preprocessing

**Subset.** The archive contains five overlapping versions of the same synthetic dataset. Only the newest, `aa_dataset-tickets-multi-lang-5-2-50-version.csv`, is used: 28,587 tickets, **16,338 of them English**. English only keeps prompts, evaluation and manual review reliable within the timebox. The 250 evaluation tickets were drawn **stratified by queue** (seed 42); both topic variants were run on the same 250.

**Fields.**

- **Input:** `subject` + `body` only. A new real ticket has nothing else.
- **Labels:** `type`, `tags`, `priority` and `queue` are labels, never input. They are used for evaluation and to derive the topic labels (D).
- **Never used:** `answer` would leak the solution.

**Preprocessing.** Every step fixes a finding of the exploration script (`analysis/explore_data.py`):

| Finding (English tickets) | Step |
|---|---|
| 16% have no subject | use the body alone |
| 740 literal `\n`, 1,105 `<br>` | replace with a space |
| placeholders `<tel_num>`, `<acc_num>` | **kept**: "an account number was given" matters for the missing-info check |
| empty texts and duplicates | removed |

**Two findings that shaped the design:**

- **72% of tickets have a near-paraphrase** with the same labels, so every train/test split keeps paraphrase groups together (a *group split*).
- **Not all labels can be used.** Figure (a) tests which labels a classifier can predict from the text of *new* tickets.
  - `type` (79%) and `tags` (77%) can be predicted well above the baseline.
  - `priority` (43% vs. a 40% baseline) and `queue` cannot, and 11% of tickets about critical outages or breaches are labelled Low priority.
  - A random split would have suggested 70% for priority. That is memorised paraphrases, not learning.

  So priority is used neither for training nor for tuning, only as a weak point of comparison.

![](fig_ml.png)

## C. Architecture and tools

| Component | Responsibility |
|---|---|
| `ticket_agent/llm.py` | the only place that calls the LLM: JSON mode, temperature 0, validation, retries, fallbacks, answer cache |
| `ticket_agent/tools/` | `missing_info`, `topic`, `urgency`, `router` |
| `ticket_agent/agent.py` | orchestrator; records a **trace** of every decision |
| `extras/ml/` | trains the topic classifier and checks which labels can be learned (figure) |
| `main.py`, `evaluate.py`, `config.py` | CLI batch run (CSV + JSON); evaluation report (PDF); all settings |

**Libraries and models** (all free and open source):

- **Ollama + Qwen2.5-7B (Apache 2.0):** local, 4-bit, fits a laptop, reliable JSON output.
- **Two interchangeable first guesses for the topic** (`TOPIC_MODE` in `config.py`). **all-MiniLM-L6-v2** embeddings compare the ticket with short topic descriptions; this needs no training and is the default. A **scikit-learn** TF-IDF + logistic-regression classifier, trained on the rule topics (below), is included as a ready-to-use alternative.
- No agent framework: plain Python is simpler at this size.

**Orchestration.** The code decides the order and the shortcuts; the models do the language understanding:

```
ticket ─► 1 missing info ─► 2 topic ─► 3 urgency ─► 4 next action ─► result + trace
            │ < 6 words: stop early, ask clarification questions
```

LLM tool-calling (a ReAct loop) was rejected. The steps have a fixed natural order, a 7B model chooses tools unreliably, every extra "what next?" call costs ~12 s on CPU, and a fixed flow can be tested and explained.

## D. Agentic workflow and behavior

**Decision logic.** The agent chooses per ticket which tools to run. The trace column shows the path.

1. **Missing info.**
   - Fewer than 6 words → stop early with clarification questions (no LLM).
   - Otherwise the LLM judges whether the problem is clear; a missing ID alone does not count.
2. **Topic: a cheap first guess, the LLM only when unsure.**
   - *Embeddings:* the ticket's similarity to each topic description. A clear winner (gap to the second topic ≥ 0.07) is used directly.
   - *Classifier:* at probability ≥ 0.7 its answer is used directly (figure b).
   - Otherwise the **LLM chooses between the top two topics**. An invalid LLM answer falls back to the first guess, marked as uncertain.
3. **Urgency.** The LLM rates it; a data-derived **keyword safety net** ("outage" is labelled High 68% of the time vs. 39% overall) may only *raise* it.
4. **Next action.** Business rules map topic + urgency to a team.
   - High urgency with topic confidence < 0.6 → supervisor.
   - Only for *Other* with Medium/High urgency does the LLM choose, from the fixed action list, with escalation as the fallback.

**Topic labels without topic data.** The dataset has no topic labels. A documented **relabeling rule** (`analysis/topic_rule.py`) derives one from the learnable `type` and `tags`:

1. billing tags → Billing;
2. Incident/Problem + breach/virus tags → Claims;
3. other Incident/Problem → Technical (or Other for marketing tags);
4. Change → Policy / Contract (Technical for changes to IT systems);
5. Request → Product / Service Information (Other for marketing).

No ticket is labelled by hand and the CSV is not modified. The classifier learns these topics **from the text**, so it works on new tickets, which have no type or tags. The rule topics also serve as an automatic reference for both variants.

**Missing or unclear information.** The output sets `needs_more_info`, lists what is missing, and gives up to three questions (e.g. *"Which system is affected?"*). The next action becomes "Request more information from customer".

**Where models are used:**

| Step | Models (main method) | Rules (complement) |
|---|---|---|
| Missing info | LLM | very short tickets skip the LLM |
| Topic | embeddings or trained classifier; LLM (few-shot) when unsure | – |
| Urgency | LLM | keywords may only raise it |
| Next action | LLM for "Other" | topic + urgency → team (company policy) |

## E. End-to-end testing and evaluation

**How it was tested.**

1. **Per-tool self-tests** (`python -m ticket_agent.tools.<tool>`) with fixed scenarios: *normal* ("charged twice"), *very short or vague* (the real ticket "Our system"), *long or complex* (multi-issue tickets), *urgent* ("platform down, data loss"), *out of scope* ("Do you offer internships?") and a *keyword trap* ("download the manual" must not match "down").
2. **Failure tests:** a stand-in LLM that returns invalid JSON, invented labels or nothing, and Ollama not running.
3. **Held-out data.** The 16,338 English tickets are split into separate parts (group split: a ticket and its paraphrases always stay in the same part):
   - **15,010 training tickets** for the classifier;
   - a **TEST set of 120 tickets** (20 per topic) that scores the classifier alone;
   - an **evaluation sample of 300 tickets** for the end-to-end runs; the **250 run tickets** come from it.

   Neither held-out part, nor any paraphrase of them, was used in training. For both runs: no run ticket has a training ticket with cosine similarity ≥ 0.5 (ids in `models/topic_splits.json`; `evaluate.py` repeats the check).
4. **Batch runs:** **two runs on the same 250 tickets**, one per topic variant, each evaluated with `evaluate.py`.
5. **Manual review:** the **same 30 random tickets were reviewed in both runs**, so the two variants are compared ticket by ticket.

**Other checks.** *Classifier on TEST:* 81.7% accuracy, macro-F1 0.81 (guessing 0.17); F1 Billing 1.00, Policy 0.95, Information 0.87, Claims 0.76, Technical 0.69, Other 0.57. *Urgency vs. dataset priority:* 37% exact (baseline 39%), 87% within one level, as expected from noisy labels.

**Results of the two runs.**

| Same 250 tickets | Embeddings + LLM | Classifier + LLM |
|---|---|---|
| **Review, same 30 tickets:** topic / action / urgency / missing info | **28 / 29 / 29 / 28** of 30 | **28 / 29 / 29 / 28** of 30 |
| Errors; needing more info | 0; 11% | 0; 11% |
| Topic decided without the LLM | 60% | 84% |
| LLM calls per ticket | 2.5 | 2.2 |
| Time per ticket, empty cache* | ~32 s | **~30 s** |
| Agrees with rule topic (baseline 66%) | 70% | 86% |
| Escalations to a supervisor | 16 (6%) | 1 |

\* On a laptop CPU, measured with no saved LLM answers: classifier on its 250-ticket run, embeddings on a 20-ticket run of a fresh install. The classifier is slightly faster because fewer tickets need the LLM. With the answer cache filled by an earlier run, reruns take 12–20 s per ticket.

**What the results showed.**

- **The embedding variant already works well.** Its topic score is 28/30, the same as the classifier's. It needs no training, so it is the default; the classifier can be switched on in `config.py`.
- **The two variants make different topic errors.** Embeddings called a billing-tool update *Policy* and a processing delay *Other*; the classifier called a marketing-strategy request and a security breach *Technical*.
- **Agreeing with the rule is not the same as being right.** The classifier agrees more with the rule (86% vs. 70%) because it was trained to copy it, mistakes included: the reviewer accepted 7 of the 9 review tickets where the embedding variant differed from the rule. A known rule gap: breaches in tickets without a *Data Breach* tag.
- **Remaining errors are shared by both variants.** A disruption of a customer's whole system was rated Medium. Twice the agent asked for a product name that was already in the ticket.
- **Prompt optimisation (hint only).** An OPRO-style prompt optimiser was also built and tested. It did not improve the LLM significantly (macro-F1 0.60 → 0.60), which supports using a cheap first guess and the LLM only as a second opinion.

**Signals to track over time.**

- **Quality:** human override rate (re-routed tickets, changed urgency); missed urgent cases ("High rated Low").
- **Behaviour:** escalation and needs-more-info rates; re-contacts after an FAQ; LLM share and fallback rate.
- **Cost and drift:** latency; topic and urgency distributions per week.

## F. Limitations and improvements

**Limitations.**

- **Data:** IT tickets interpreted as insurance tickets; synthetic, with many paraphrases; no true topic or urgency labels.
- **Topic reference:** the rule depends on tags, so missing tags cause errors (the breach tickets). The 81.7% measures how well the classifier copies the rule. The speed comparison uses runs of different sizes.
- **Urgency and missing info:** whole-system disruptions can still be rated Medium; the missing-info check sometimes asks for details that are already given (2 of 30).
- **Scope:** English only, although German is 43% of the data; ~12 s per LLM call on CPU.
- **Testing:** the same 30 reviewed tickets in both runs, by the developer rather than domain experts; scripted scenario tests, no pytest suite.

**With two more weeks.**

1. **Gold set:** ~300 tickets labelled blind by domain experts, to measure the rule and both topic variants.
2. **Better topic labels:** correct the rule topics with the LLM's text-based judgement (e.g. untagged breaches) before training.
3. **Urgency and missing info:** "whole system" or one strong keyword raises Medium to High; better missing-info examples; agents' corrections as labels.
4. **Multilingual and deployment:** German classifier and prompts; FastAPI in Docker on AWS (EC2 GPU with vLLM, SQS, CloudWatch dashboards for the signals in E).
