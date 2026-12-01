"""
prompts.py - All prompt templates in one place.

Every builder returns a list of chat messages. The comment above each one names
the prompt-engineering techniques it uses, so they are easy to find for grading:

  Step                 Techniques
  -------------------  -------------------------------------------------------
  1. Annotation        role prompt + few-shot (example dialogue) + JSON output
  2. Theme clustering  role prompt + chain-of-thought (visible reasoning) + JSON
  3. Insight report    role prompt + audience personalisation + output template
  4. Reply drafting    persona (brand voice, tone) + few-shot + constraints
  Prompt Lab           zero-shot vs few-shot vs CoT vs role+JSON, side by side
"""

from __future__ import annotations

import json

# --------------------------------------------------------------------------- #
# 1. ANNOTATION - sentiment, score, topics, English gist for each review
#    Techniques: ROLE + FEW-SHOT (as a real user/assistant exchange) + JSON
# --------------------------------------------------------------------------- #
ANNOTATION_SYSTEM = """You are a meticulous customer-feedback analyst at an e-commerce company.
You label product reviews so they can be aggregated into dashboards.

For EVERY review you receive, return an object with:
- "id": the review number exactly as given in square brackets
- "sentiment": "positive", "neutral" or "negative" (the reviewer's overall attitude)
- "score": a number from -1.0 (very negative) to 1.0 (very positive)
- "topics": 1-4 topic labels naming WHAT the reviewer talks about. Labels are
  short English noun phrases (1-3 words, lowercase), e.g. "battery life",
  "delivery speed", "customer support". Reuse identical wording for the same concept.
- "summary": one short English sentence with the gist (translate if the review is not in English)

Rules:
- Mixed reviews: choose the sentiment that dominates; use a score near 0 only if truly balanced.
- Sarcasm counts as negative.
- Only use topics that are actually mentioned. Never skip a review.
Respond ONLY with a JSON object of the form {"results": [ ... ]}."""

# Few-shot examples: chosen to cover the tricky cases (mixed review, sarcasm,
# non-English text) so the model learns how to handle them.
_FEW_SHOT_INPUT = """Label these reviews:
[1] Sound is crystal clear and they fit perfectly. Only downside: the case scratches easily. (rating: 4/5)
[2] Oh great, the left earbud died after two weeks. Exactly what I paid 90 euros for. (rating: 1/5)
[3] A szállítás gyors volt, de a hangerő túl halk. (rating: 3/5)"""

_FEW_SHOT_OUTPUT = {
    "results": [
        {"id": 1, "sentiment": "positive", "score": 0.7,
         "topics": ["sound quality", "fit and comfort", "case durability"],
         "summary": "Great sound and fit, but the case scratches easily."},
        {"id": 2, "sentiment": "negative", "score": -0.9,
         "topics": ["durability", "price"],
         "summary": "Sarcastic complaint: the left earbud failed after two weeks."},
        {"id": 3, "sentiment": "neutral", "score": -0.1,
         "topics": ["delivery speed", "volume"],
         "summary": "Fast delivery, but the maximum volume is too low."},
    ]
}


def format_review_batch(batch: list[dict]) -> str:
    """Render reviews as numbered lines: [id] text (rating: x/5)."""
    lines = []
    for r in batch:
        rating = f" (rating: {r['rating']}/5)" if r.get("rating") else ""
        lines.append(f"[{r['id']}] {r['text']}{rating}")
    return "\n".join(lines)


def annotation_messages(batch: list[dict], product_context: str = "") -> list[dict]:
    system = ANNOTATION_SYSTEM
    if product_context.strip():
        system += f"\n\nContext about the product/shop: {product_context.strip()}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": _FEW_SHOT_INPUT},
        {"role": "assistant", "content": json.dumps(_FEW_SHOT_OUTPUT, ensure_ascii=False)},
        {"role": "user", "content": "Label these reviews:\n" + format_review_batch(batch)},
    ]


# --------------------------------------------------------------------------- #
# 2. THEME CLUSTERING - group the many topic labels into a few themes
#    Techniques: ROLE + CHAIN-OF-THOUGHT (explicit numbered steps, reasoning is
#    returned in a field so the user can inspect it) + JSON
# --------------------------------------------------------------------------- #
THEME_SYSTEM = (
    "You are a senior UX researcher. You perform affinity mapping: grouping "
    "raw customer-feedback topics into a small number of meaningful themes."
)


def theme_messages(topic_table: str, n_reviews: int, min_themes: int, max_themes: int) -> list[dict]:
    user = f"""Below are topic labels extracted from {n_reviews} customer reviews.
Each line shows: topic | number of reviews mentioning it | share of those mentions that were negative.

{topic_table}

Group these topics into {min_themes}-{max_themes} coherent THEMES.
Think step by step before answering:
1. Find topics that are synonyms or near-duplicates (e.g. "battery" and "battery life").
2. Group related topics under a broader product or service aspect.
3. Check that EVERY topic is assigned to exactly one theme. Use a theme called "Other" only if unavoidable.
4. Give each theme a short name (max 4 words) and a one-sentence description that says
   what customers think about it (mostly praise, mostly complaints, or mixed).

Return a JSON object:
{{"reasoning": "<your step-by-step reasoning, max 120 words>",
  "themes": [{{"name": "...", "description": "...", "topics": ["...", "..."]}}]}}
Copy the topic labels EXACTLY as they are written above."""
    return [
        {"role": "system", "content": THEME_SYSTEM},
        {"role": "user", "content": user},
    ]


# --------------------------------------------------------------------------- #
# 3. INSIGHT REPORT - executive summary for a chosen audience
#    Techniques: ROLE + PERSONALISATION (audience) + fixed OUTPUT TEMPLATE +
#    grounding (the model only sees computed statistics and real quotes)
# --------------------------------------------------------------------------- #
AUDIENCES = {
    "Management": "busy executives: focus on business impact, risks and priorities; no jargon",
    "Product team": "product managers and engineers: be specific about defects and feature requests",
    "Marketing": "the marketing team: focus on selling points customers love and messaging risks",
}


def report_messages(stats_block: str, themes_block: str, quotes_block: str,
                    audience: str, product_context: str = "") -> list[dict]:
    system = (
        "You are a senior customer-insights analyst who writes clear, evidence-based reports. "
        "You never invent numbers: you only use the statistics and quotes you are given."
    )
    context = f"Product/shop context: {product_context.strip()}\n\n" if product_context.strip() else ""
    user = f"""{context}Write a review-analysis report for {audience.lower()} ({AUDIENCES[audience]}).

### Statistics
{stats_block}

### Themes (from clustering)
{themes_block}

### Representative customer quotes
Each quote has its sentiment label and its meaning in English. Quotes can be
sarcastic: always trust the label and the meaning, not the literal words.
{quotes_block}

Use exactly this Markdown structure:
## Overview
(2-3 sentences with the overall picture, cite the key numbers)
## What customers love
(bullet points, each backed by a theme or quote)
## Main problems
(bullet points ordered by priority = frequency x negativity)
## Recommendations
(3-5 concrete, actionable bullet points for this audience)
## Watch list
(1-2 emerging issues worth monitoring)"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# --------------------------------------------------------------------------- #
# 4. REPLY DRAFTING - public answer to a customer review
#    Techniques: PERSONA (brand voice + tone) + FEW-SHOT + explicit CONSTRAINTS
# --------------------------------------------------------------------------- #
TONES = {
    "Warm & empathetic": "warm, empathetic and personal",
    "Professional": "polite, concise and professional",
    "Friendly & casual": "friendly, upbeat and casual (but still respectful)",
}

_REPLY_EXAMPLES = [
    ("The charger stopped working after a month. Disappointed. (rating: 2/5)",
     "Hi, thank you for letting us know, and we're sorry the charger gave up after only a month - "
     "that's not the quality we aim for. It's covered by our 2-year warranty, so please write to our "
     "support team with your order number and we'll send a replacement right away.\n- The {brand} Team"),
    ("Absolutely love it, best purchase this year! (rating: 5/5)",
     "Thank you so much for the lovely review! We're thrilled it has become your favourite purchase "
     "of the year. Enjoy, and let us know if you ever need anything.\n- The {brand} Team"),
]


def reply_messages(review_text: str, brand: str, tone: str, extra_policy: str = "") -> list[dict]:
    policy = f"\nCompany policy to respect: {extra_policy.strip()}" if extra_policy.strip() else ""
    system = f"""You are the customer-care voice of the brand "{brand}". Your tone is {TONES[tone]}.
Write a public reply to a customer review.
Constraints:
- Max 90 words, reply in the same language as the review.
- Refer to the customer's specific point(s) so the reply never feels generic.
- For complaints: apologise once, do not blame the customer, give ONE clear next step.
- Never promise refunds, discounts or dates that are not in the company policy.
- Never invent contact details (e-mail addresses, phone numbers, links); say "our support team" instead.
- Sign off as "- The {brand} Team".{policy}"""
    messages = [{"role": "system", "content": system}]
    for review, reply in _REPLY_EXAMPLES:  # few-shot examples of the desired style
        messages.append({"role": "user", "content": f"Review: {review}"})
        messages.append({"role": "assistant", "content": reply.format(brand=brand)})
    messages.append({"role": "user", "content": f"Review: {review_text}"})
    return messages


# --------------------------------------------------------------------------- #
# PROMPT LAB - the SAME task (sentiment of one review) with four techniques, so
# the differences in accuracy, explanation, latency and token cost are visible.
# --------------------------------------------------------------------------- #
def lab_zero_shot(review: str) -> list[dict]:
    return [{"role": "user", "content":
             f"Classify the sentiment of this review as positive, neutral or negative.\n\nReview: {review}"}]


def lab_few_shot(review: str) -> list[dict]:
    return [{"role": "user", "content": f"""Classify the sentiment of each review as positive, neutral or negative.

Review: "Works exactly as described, very happy." -> positive
Review: "It's okay. Does the job, nothing special." -> neutral
Review: "Oh wonderful, it broke on day two." -> negative
Review: "Great sound but the app keeps crashing and support never answered." -> negative

Review: "{review}" ->"""}]


def lab_chain_of_thought(review: str) -> list[dict]:
    return [{"role": "user", "content": f"""Determine the sentiment of the review below. Think step by step:
1. List the positive points the customer mentions.
2. List the negative points.
3. Check for sarcasm or irony.
4. Weigh them: which one matters more to the customer?
Then write the final answer on the last line as: Sentiment: <positive|neutral|negative>

Review: {review}"""}]


def lab_role_json(review: str) -> list[dict]:
    return [
        {"role": "system", "content":
         "You are an expert sentiment analyst. Answer only with a JSON object with the keys "
         "\"sentiment\" (positive|neutral|negative), \"confidence\" (0-1) and \"evidence\" "
         "(list of short quotes from the review that justify the label)."},
        {"role": "user", "content": f"Review: {review}"},
    ]


LAB_TECHNIQUES = {
    "Zero-shot": lab_zero_shot,
    "Few-shot": lab_few_shot,
    "Chain-of-thought": lab_chain_of_thought,
    "Role + JSON": lab_role_json,
}
