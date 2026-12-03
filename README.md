# 🔎 AI Review Analyzer

A standalone generative-AI web app that turns a pile of online-shop reviews into
**sentiment labels, topics, themes, a written insight report and reply drafts**.
It was built for the *Introduction to Generative AI* course (individual project).

**Problem it solves:** a shop with hundreds of reviews (in several languages)
cannot read them all. Star ratings alone do not say *why* customers are unhappy.
This app finds the recurring themes, ranks the problems by priority, writes a
report for a chosen audience and drafts public replies to unhappy customers.

**Author:** Jargalmaa Ariunbold (Neptun: L1H9H9)

## AI used

**In the app**

| What | Details |
|---|---|
| API provider | [Groq](https://console.groq.com) (OpenAI-compatible endpoint, called through the `openai` Python SDK) |
| Models | `openai/gpt-oss-120b` (default), `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` |
| Tasks done by the LLM | sentiment and topic labelling, grouping topics into themes, writing the report, drafting replies |
| Prompt techniques | role prompting, few-shot, chain-of-thought, zero-shot, JSON output, self-repair, grounding, constraints |
| Parameters | temperature, max_tokens, top_p, reasoning effort (set per step) |
| Classical ML (for comparison) | TF-IDF + K-Means (scikit-learn) |

**While building it**

I used an AI coding assistant (Claude) to help write, debug and document the code.
I designed the project, tested every part with the real API, ran the Prompt Lab
experiments and checked the results myself.

---

## Features

| Tab | What it does |
|---|---|
| **1 · Data** | Load the sample dataset, upload a CSV/TXT or paste reviews. Choose the text and rating columns. Cleaning removes empty rows and duplicates and shortens very long reviews. |
| **2 · Analyze** | Runs the multi-step LLM pipeline with a live progress bar (see below). |
| **3 · Insights** | KPIs, sentiment and theme charts, a theme table ranked by priority, the model's chain-of-thought, a star rating vs. AI score check, a TF-IDF + K-Means baseline and the generated report. |
| **4 · Replies** | Drafts replies to customers in a brand persona with a selectable tone and a company policy. |
| **5 · Prompt Lab** | Runs the same review through 4 prompting techniques side by side (answer, latency, tokens), plus a temperature experiment. |
| **6 · Export** | Downloads the annotated CSV, a Markdown report, the themes as JSON and the reply drafts as CSV. |

## Pipeline

```
reviews ──► 1. Annotate (LLM, batched)       sentiment, score -1..1, topics, English gist
        ──► 2. Cluster topics → themes (LLM) chain-of-thought affinity mapping
        ──► 3. Statistics (pandas)           volume, negative share, priority = volume × negativity
        ──► 4. Report (LLM)                  grounded on the computed numbers + real quotes
        ──► 5. Replies (LLM, on demand)      persona + few-shot
```

The steps are chained: the topics from step 1 are the input of step 2, and the
statistics from step 3 are the input of step 4. This is real multi-step
processing, not a single question and answer.

## Prompt engineering techniques

All prompts are in [`prompts.py`](prompts.py), and each one has a comment naming its technique.

| Technique | Where | Why |
|---|---|---|
| **Role / persona prompting** | every step (feedback analyst, UX researcher, insights analyst, brand support agent) | sets expertise, vocabulary and standards |
| **Few-shot (as a real dialogue)** | annotation, reply drafting, Prompt Lab | the examples cover the hard cases: a mixed review, sarcasm, Hungarian text |
| **Chain-of-thought** | theme clustering, Prompt Lab | numbered reasoning steps; the reasoning is returned in a JSON field so the user can inspect it |
| **Zero-shot** | Prompt Lab | baseline for comparison |
| **Structured output (JSON + schema)** | annotation, clustering | JSON mode + Pydantic validation make the results machine-readable |
| **Self-repair prompting** | `llm.py → chat_json` | invalid JSON is sent back to the model together with the error, and it is asked to fix it |
| **Personalisation / audience adaptation** | report (Management / Product team / Marketing) | the same data gives a different emphasis for each reader |
| **Grounding + output template** | report | the model only receives computed statistics and real quotes, and must fill in a fixed Markdown structure. This reduces invented numbers |
| **Constraints** | replies (word limit, same language, no unauthorised promises) | safe output that can be published |

### Experimentation (Prompt Lab)
The *Prompt Lab* tab gives the same review to four techniques and shows the answer,
latency and token cost of each. I tested 4 tricky reviews on two models
(December 2026, Groq, temperature 0, reasoning effort `low`, max_tokens 1000).
The expected label is in brackets; ❌ marks a wrong answer. Role + JSON also shows
the model's own confidence.

**`openai/gpt-oss-120b`**

| Review (expected) | Zero-shot | Few-shot | Chain-of-thought | Role + JSON | Tokens Z / F / C / R |
|---|---|---|---|---|---|
| "Oh fantastic, the battery lasts a whole 40 minutes. Truly revolutionary." (negative, sarcasm) | negative | negative | negative | negative (0.96) | 129 / 195 / 290 / 231 |
| "The sound is great and delivery was quick, but the app crashes constantly and support never replied." (negative, mixed) | negative | negative | negative | negative (0.82) | 138 / 210 / 325 / 252 |
| "Nem rossz, de a tok két hét után eltört." (negative, Hungarian: *not bad, but the case broke after two weeks*) | negative | negative | negative | negative (0.82) | 149 / 224 / 364 / 287 |
| "It's fine I guess. Does what it says." (neutral) | neutral | neutral | ❌ positive (2 of 7 runs) | neutral (0.90) | 120 / 211 / 364 / 223 |

**`openai/gpt-oss-20b`** (smaller, faster model)

| Review (expected) | Zero-shot | Few-shot | Chain-of-thought | Role + JSON | Tokens Z / F / C / R |
|---|---|---|---|---|---|
| sarcastic battery (negative) | ❌ positive | ❌ positive (4 of 4 runs) | negative | ❌ positive (0.95) | 119 / 208 / 305 / 238 |
| mixed: sound + app crash (negative) | negative | negative | negative | negative (0.92) | 154 / 223 / 303 / 219 |
| Hungarian (negative) | negative | negative | negative | negative (0.80) | 151 / 218 / 381 / 285 |
| "It's fine I guess." (neutral) | neutral | neutral | ❌ negative (7 of 7 runs) | neutral (0.70) | 148 / 203 / 343 / 230 |

**What the experiment shows**

- **Model size matters more than technique for easy cases.** The 120B model got sarcasm, the mixed review and the Hungarian review right with every technique, even zero-shot.
- **Chain-of-thought rescues the small model on sarcasm.** `gpt-oss-20b` was fooled by "fantastic" / "revolutionary" in zero-shot, few-shot *and* role + JSON. Only CoT, which explicitly asks "check for sarcasm or irony", got it right. The single sarcastic few-shot example was not enough for this model (4 of 4 runs wrong).
- **Chain-of-thought can also hurt.** On the plain neutral review, CoT made both models "over-think". It lists one positive point and one negative point, then picks a side: the 20B model said *negative* in 7 of 7 runs, the 120B model said *positive* in 2 of 7. Zero-shot and few-shot were correct every time.
- **Temperature 0 is not fully deterministic.** The same CoT prompt gave different labels across runs on the 120B model, so important classifications should be checked on several runs or with a more reliable technique.
- **Cost:** compared with zero-shot, CoT used about 2–3× the tokens, few-shot about 1.4–1.8× (the examples are in the prompt), and role + JSON about 1.4–2×, the extra going to its confidence score and evidence quotes. All calls took under 1 second on Groq.
- **Confidence scores are not reliable.** The 20B model was 95% "confident" in its wrong sarcasm label.

**Design decisions that follow from this:**
- The batched annotation step uses **role + few-shot + JSON** with `gpt-oss-120b` as the default. It is cheap, and it was correct on all of these cases.
- The few-shot examples include a sarcastic review on purpose.
- **Chain-of-thought** is used only for theme clustering, where step-by-step reasoning (merging synonyms, grouping) is what is needed, not for single-label classification.

## Parameters

Each step has its own recommended temperature and `max_tokens`, and all of them can be changed in the sidebar:

| Step | temperature | max_tokens | Reason |
|---|---|---|---|
| Annotation | 0.0 | 2048 | classification should be deterministic and repeatable |
| Clustering | 0.2 | 1500 | stable grouping with a little flexibility in naming |
| Report | 0.4 | 1200 | fluent writing that stays factual |
| Replies | 0.7 | 600 | varied, human-sounding wording (the 90-word limit is in the prompt; the extra tokens are for reasoning) |

Other settings: **top_p** (nucleus sampling, global), the **model**, **reasoning effort**
(for reasoning models) and the **batch size** (reviews per API call).

**Models.** The model list is loaded live from Groq, because Groq retires models regularly
(the Llama 3.x models from the course labs were no longer available in December 2026).
Recommended: `openai/gpt-oss-120b` (best quality), `openai/gpt-oss-20b` (faster) and
`qwen/qwen3.8-27b` (very fast, no reasoning). The gpt-oss models are *reasoning models*:
they think before answering, and those hidden tokens count against `max_tokens`. That
is why the app sends Groq's `reasoning_effort` parameter (default `low`).
The temperature experiment in the Prompt Lab shows the effect of temperature directly.

## Error handling

| Situation | Behaviour |
|---|---|
| Missing or invalid API key | clear message; the pipeline stops (`fatal` error) |
| Rate limit (HTTP 429) | waits for the `retry-after` header (or exponential backoff), up to 3 retries |
| Timeout / network error / 5xx | exponential backoff retry, then a friendly message |
| Model not found, bad request | readable message from the API error body; the model list is fetched live so retired models are not offered |
| Reasoning model uses all tokens before answering | specific message: raise max_tokens or lower reasoning effort |
| Invalid / truncated JSON | self-repair retry; a truncated answer suggests increasing `max_tokens` |
| One batch fails | the other batches continue; the failed reviews are marked `unprocessed` and listed |
| Model skips or invents review ids | invented ids are ignored, skipped ones are reported |
| Report step fails | the annotations and themes are kept and still shown |
| Empty input, empty file, bad CSV, unknown encoding | validated before any API call (UTF-8 → CP1250 → Latin-1 fallback, delimiter sniffing) |
| Very large input | capped at 300 reviews × 1,500 characters (free-tier limits) |
| Out-of-range score or wrong-case label | Pydantic validators clamp or normalise it |

The sidebar shows the number of API calls, tokens used and automatic retries.

## Design decisions

- **Groq through the `openai` SDK.** Groq is free and fast, and its endpoint is OpenAI-compatible. The same code works with OpenAI by changing the base URL. Both packages are in the course `requirements.txt`.
- **Batching.** 10 reviews per call means about 5 calls for 30 reviews instead of 30. This protects the free-tier rate limit, and the model sees comparable reviews together, so its topic labels are more consistent.
- **Two-level topics → themes.** Free-text topics are precise but too many. A second LLM pass merges synonyms ("battery", "battery life") into a few themes. A model cannot do this reliably in one step over hundreds of reviews.
- **The LLM labels, pandas counts.** All numbers in the report are computed in Python, so the LLM never does arithmetic. This avoids invented statistics.
- **Classical baseline.** TF-IDF + K-Means is shown next to the LLM themes. It shows what the LLM adds: it merges synonyms, understands several languages and knows whether a theme is praise or a complaint.
- **No Streamlit code in the logic modules**, so `llm.py` / `analysis.py` / `prompts.py` can be tested or reused on their own.

## Project structure

```
review_analyzer/
├── app.py              Streamlit UI (6 tabs)
├── analysis.py         pipeline steps, schemas, statistics, baseline, export
├── prompts.py          every prompt template, labelled by technique
├── llm.py              API client: parameters, retries, error mapping, JSON validation
├── sample_reviews.csv  30 fictional earbud reviews (EN / HU / DE, includes sarcasm)
├── docs/AI_Review_Analyzer_Documentation.pdf            project documentation (short, 4 pages)
├── docs/AI_Review_Analyzer_Documentation_detailed.pdf   detailed documentation (13 pages)
├── requirements.txt
└── .env.example
```

## How to run

```bash
conda create --name genai python=3.10
conda activate genai
pip install -r requirements.txt
cp .env.example .env        # then paste your free key from https://console.groq.com/keys
streamlit run app.py
```

You can also paste the key in the sidebar instead of using a `.env` file.
Start with **Sample dataset → Use these reviews → Analyze → Run analysis**.

## Limitations & possible extensions

- The free tier limits requests and tokens per minute, so large files run slowly (the app retries automatically).
- Results depend on the model (see the Prompt Lab tables): `gpt-oss-20b` misses sarcasm unless chain-of-thought is used.
- Extensions: embedding-based clustering (sentence-transformers), saving runs to a SQLite history, comparing two products, and an image/multimodal input for review photos.
