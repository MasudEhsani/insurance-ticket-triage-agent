---
title: "Insurance Support Ticket Triage Agent: Technical Document"
---

# Insurance Support Ticket Triage Agent

**Technical document.** A local agent (Ollama `qwen2.5:7b`, scikit-learn, sentence embeddings, Python) that reads support tickets and returns **topic, urgency, next action, missing information and notes**. It combines the technical design, the data and ML analysis and the evaluation of the final 250-ticket run. Code: `ticket_agent/` (core), `analysis/` (data analysis), `extras/` (classifier training, prompt optimisation).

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

**Subset.** The archive contains five overlapping versions of the same synthetic dataset. Only the newest, `aa_dataset-tickets-multi-lang-5-2-50-version.csv`, is used: 28,587 tickets, **16,338 of them English**. English only keeps prompts, evaluation and manual review reliable within the timebox. The batches were drawn **stratified by queue** (seed 42): 300 tickets for version 1, 250 for the final run.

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

- **Ollama + Qwen2.5-7B (Apache 2.0):** local, 4-bit, fits a laptop, reliable JSON output. **all-MiniLM-L6-v2** embeddings serve as a fallback when no classifier is trained.
- **scikit-learn:** TF-IDF + logistic regression for topics: fast, transparent and the most accurate topic method tested. No agent framework: plain Python is simpler at this size.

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
   - The classifier predicts the topic. At probability ≥ 0.7 its answer is used directly (figure b).
   - Otherwise the **LLM chooses between the classifier's top two topics**.
   - An invalid LLM answer falls back to the classifier's guess, marked as uncertain.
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

No ticket is labelled by hand and the CSV is not modified. The classifier learns these topics **from the text**, so it works on new tickets, which have no type or tags.

**Missing or unclear information.** The output sets `needs_more_info`, lists what is missing, and gives up to three questions (e.g. *"Which system is affected?"*). The next action becomes "Request more information from customer".

**Where models are used:**

| Step | Models (main method) | Rules (complement) |
|---|---|---|
| Missing info | LLM | very short tickets skip the LLM |
| Topic | trained classifier; LLM (few-shot) when unsure | – |
| Urgency | LLM | keywords may only raise it |
| Next action | LLM for "Other" | topic + urgency → team (company policy) |

## E. End-to-end testing and evaluation

**How it was tested.**

1. **Per-tool self-tests** (`python -m ticket_agent.tools.<tool>`) with fixed scenarios:
   - *normal*: "charged twice", "cannot log in";
   - *very short or vague*: "Facing problems", the real ticket "Our system";
   - *long or complex*: multi-issue tickets from the dataset;
   - *urgent*: "critical outage, platform down, data loss";
   - *out of scope*: "Do you offer internships?";
   - *keyword trap*: "download the manual" must not match "down".

2. **Failure tests:** a stand-in LLM that returns invalid JSON, invented labels or nothing, and Ollama not running.
3. **Batch runs:** version 1 (300 tickets, embedding topics) and the final run (250 tickets). Both were evaluated with `evaluate.py`.
4. **Manual review:** 30 tickets from version 1.
5. **Held-out tests:** 120 TEST tickets (20 per topic). These tickets and all their paraphrases were never used in training.

**Results.**

| Check | Result |
|---|---|
| Final run: robustness and cost | **0 errors**; 2.2 LLM calls per ticket; 11% need more info; 1 escalation |
| Final run: who decided the topic | the classifier alone for **84%** of tickets; the LLM for 15%; 1 LLM failure handled by the fallback |
| Final run: topic vs. rule topic | **86%** agreement (baseline 66%); **96%** where the classifier decided alone |
| Topic classifier on TEST | **81.7% accuracy, macro-F1 0.81** (guessing 0.17); F1 Billing 1.00, Policy 0.95, Information 0.87, Claims 0.76, Technical 0.69, Other 0.57 |
| Earlier comparison (5-topic version, 100 tickets) | macro-F1: classifier **0.79**, LLM alone 0.60, embeddings 0.49 |
| Final run: urgency vs. dataset priority | 37% exact (baseline 39%), **87% within one level**; low agreement is expected from noisy labels |
| Manual review (version 1, 30 tickets) | action **30/30**, urgency **28/30**, missing-info decision **28/30**, topic **22/30** |

**What the results showed.**

- **Information requests needed their own topic.** All 8 topic errors in the manual review were information requests called *Other*. That led to the sixth topic and to the classifier, which replaced the embedding step: in the comparison it scored 0.79 macro-F1 against 0.49 for embeddings.
- **When the LLM disagrees with the rule, the LLM is often right.** On the 38 hard tickets it decided, its agreement with the rule is low (29%). But 12 of its 27 "disagreements" are tickets whose text describes a data breach while the ticket lacks the *Data Breach* tag. The LLM correctly says *Claims*; the rule's tag-based logic misses them.
- **Prompt optimisation (hint only).** An automatic, OPRO-style prompt optimiser was also built and tested. In the 5-topic test it did not improve the LLM significantly (macro-F1 0.60 → 0.60). This supports using the classifier first and the LLM only as a second opinion.

**Signals to track over time.**

- **Quality:** human override rate (re-routed tickets, changed urgency); missed urgent cases ("High rated Low").
- **Behaviour:** escalation and needs-more-info rates; re-contacts after an FAQ answer; share of tickets sent to the LLM; LLM fallback rate.
- **Cost and drift:** latency; topic and urgency distributions per week.

## F. Limitations and improvements

**Limitations.**

- **Data:** IT tickets interpreted as insurance tickets; synthetic, with many paraphrases; no true topic or urgency labels.
- **Topic reference:** the rule uses tags, and missing tags cause errors (the breach tickets above). The classifier's 81.7% measures how well it copies the rule, not true accuracy.
- **Urgency:** the safety net needs two keywords to raise to High (the one urgency error in the review).
- **Scope:** English only, although German is 43% of the data; ~12 s per LLM call on CPU.
- **Testing:** the manual review covers 30 tickets from version 1; the final run has not been reviewed by hand yet; the scenario tests are scripted, not a pytest suite.

**With two more weeks.**

1. **Gold set:** about 300 tickets labelled blind by domain experts, to measure the rule, the classifier and the LLM against human truth.
2. **Better topic labels:** use the LLM's text-based judgement, which caught the untagged breaches, to correct the rule topics before training.
3. **Urgency:** a single strong keyword raises Medium to High; agents' corrections become labels, and the prompt optimiser is re-run on them.
4. **Multilingual:** a multilingual classifier and prompts for German.
5. **Deployment:** FastAPI in Docker; on AWS an EC2 GPU instance (vLLM), SQS for incoming tickets, CloudWatch dashboards for the signals in E.
