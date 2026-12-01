"""
analysis.py - The multi-step review-analysis pipeline.

    load & clean  ->  1. annotate (LLM, batched)  ->  2. cluster topics into
    themes (LLM, CoT)  ->  3. statistics (pandas)  ->  4. report (LLM)
                       ->  5. reply drafts (LLM)   ->  export

Plus a classical-ML baseline (TF-IDF + K-Means) to compare against the LLM
themes. The functions here contain no Streamlit code so they can be tested on
their own.
"""

from __future__ import annotations

import io
from collections import Counter
from typing import Callable, Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator

import prompts
from llm import LLMClient, LLMError

MAX_REVIEWS = 300        # protects the free-tier rate limit
MAX_REVIEW_CHARS = 1500  # very long reviews are truncated to save tokens
TEXT_COLUMN_HINTS = ("review", "text", "comment", "content", "body", "feedback", "velemeny")
RATING_COLUMN_HINTS = ("rating", "stars", "score", "csillag")


# --------------------------------------------------------------------------- #
# Pydantic schemas for the structured LLM outputs
# --------------------------------------------------------------------------- #
class ReviewAnnotation(BaseModel):
    id: int
    sentiment: Literal["positive", "neutral", "negative"]
    score: float = 0.0
    topics: list[str] = Field(default_factory=list)
    summary: str = ""

    @field_validator("sentiment", mode="before")
    @classmethod
    def _normalise_sentiment(cls, v):
        return str(v).strip().lower()

    @field_validator("score", mode="before")
    @classmethod
    def _clamp_score(cls, v):
        try:
            return max(-1.0, min(1.0, float(v)))
        except (TypeError, ValueError):
            return 0.0

    @field_validator("topics", mode="before")
    @classmethod
    def _clean_topics(cls, v):
        if isinstance(v, str):
            v = [v]
        return [str(t).strip().lower() for t in (v or []) if str(t).strip()][:4]


class AnnotationBatch(BaseModel):
    results: list[ReviewAnnotation]


class Theme(BaseModel):
    name: str
    description: str = ""
    topics: list[str] = Field(default_factory=list)


class ThemeResult(BaseModel):
    reasoning: str = ""
    themes: list[Theme]


# --------------------------------------------------------------------------- #
# Loading & cleaning
# --------------------------------------------------------------------------- #
def read_uploaded_file(name: str, data: bytes) -> pd.DataFrame:
    """Read a CSV or TXT upload. Raises ValueError with a readable message."""
    if not data:
        raise ValueError("The uploaded file is empty.")
    lower = name.lower()
    if lower.endswith(".txt"):
        text = _decode(data)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return pd.DataFrame({"review": lines})
    if lower.endswith(".csv"):
        text = _decode(data)
        try:
            # sep=None + python engine sniffs ',' ';' or tab automatically
            return pd.read_csv(io.StringIO(text), sep=None, engine="python")
        except Exception as exc:  # pandas raises many different error types
            raise ValueError(f"Could not parse the CSV file: {exc}") from exc
    raise ValueError("Unsupported file type. Please upload a .csv or .txt file.")


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1250", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode the file (unknown text encoding).")


def guess_column(columns: list[str], hints: tuple[str, ...]) -> str | None:
    for col in columns:
        if any(h in str(col).lower() for h in hints):
            return col
    return None


def prepare_reviews(df: pd.DataFrame, text_col: str, rating_col: str | None) -> tuple[pd.DataFrame, list[str]]:
    """Clean the raw table into columns: id, text, rating.

    Returns the cleaned table and a list of notes describing what was changed,
    so the user understands why the row count may differ from the file.
    """
    notes: list[str] = []
    out = pd.DataFrame({"text": df[text_col].astype("string").str.strip()})
    if rating_col:
        out["rating"] = pd.to_numeric(df[rating_col], errors="coerce")
    else:
        out["rating"] = pd.NA

    before = len(out)
    out = out[out["text"].notna() & (out["text"].str.len() >= 3)]
    if (dropped := before - len(out)):
        notes.append(f"Removed {dropped} empty or too short row(s).")

    before = len(out)
    out = out.drop_duplicates(subset="text")
    if (dropped := before - len(out)):
        notes.append(f"Removed {dropped} duplicate review(s).")

    long_mask = out["text"].str.len() > MAX_REVIEW_CHARS
    if long_mask.any():
        out.loc[long_mask, "text"] = out.loc[long_mask, "text"].str.slice(0, MAX_REVIEW_CHARS) + "..."
        notes.append(f"Truncated {int(long_mask.sum())} very long review(s) to {MAX_REVIEW_CHARS} characters.")

    if len(out) > MAX_REVIEWS:
        notes.append(f"Only the first {MAX_REVIEWS} of {len(out)} reviews are analysed (free-tier rate limit).")
        out = out.head(MAX_REVIEWS)

    out = out.reset_index(drop=True)
    out.insert(0, "id", range(1, len(out) + 1))
    return out, notes


# --------------------------------------------------------------------------- #
# Step 1 - annotation (batched)
# --------------------------------------------------------------------------- #
def annotate_reviews(
    client: LLMClient,
    reviews: pd.DataFrame,
    batch_size: int,
    temperature: float,
    max_tokens: int,
    product_context: str = "",
    progress: Callable[[float, str], None] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Label every review. Batching several reviews per request reduces the
    number of API calls (rate limit!) and gives the model comparative context.

    A failing batch does not abort the run: its reviews are marked as
    'unprocessed' and the error is reported. Only fatal errors (bad key) stop.
    """
    # Plain Python values only (pandas NA/NaN must not reach the prompt).
    records = [
        {"id": int(r.id), "text": str(r.text), "rating": _clean_rating(r.rating)}
        for r in reviews.itertuples()
    ]
    annotations: dict[int, ReviewAnnotation] = {}
    errors: list[str] = []
    batches = [records[i:i + batch_size] for i in range(0, len(records), batch_size)]

    for n, batch in enumerate(batches, start=1):
        if progress:
            progress((n - 1) / len(batches), f"Annotating batch {n}/{len(batches)}...")
        batch_ids = {r["id"] for r in batch}
        try:
            result = client.chat_json(
                prompts.annotation_messages(batch, product_context),
                AnnotationBatch,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except LLMError as exc:
            if exc.fatal:
                raise
            errors.append(f"Batch {n} (reviews {min(batch_ids)}-{max(batch_ids)}): {exc}")
            continue
        for ann in result.results:
            if ann.id in batch_ids:  # ignore hallucinated ids
                annotations[ann.id] = ann
        missing = batch_ids - annotations.keys()
        if missing:
            errors.append(f"Batch {n}: the model skipped review(s) {sorted(missing)}.")

    if progress:
        progress(1.0, "Annotation finished.")

    out = reviews.copy()
    out["sentiment"] = out["id"].map(lambda i: annotations[i].sentiment if i in annotations else "unprocessed")
    out["score"] = pd.to_numeric(
        out["id"].map(lambda i: annotations[i].score if i in annotations else None), errors="coerce")
    out["topics"] = out["id"].map(lambda i: annotations[i].topics if i in annotations else [])
    out["summary"] = out["id"].map(lambda i: annotations[i].summary if i in annotations else "")
    return out, errors


def _clean_rating(value) -> str | None:
    """Turn 4.0 -> '4', 4.5 -> '4.5', NaN/NA -> None."""
    if value is None or pd.isna(value):
        return None
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:g}"


# --------------------------------------------------------------------------- #
# Step 2 - topic -> theme clustering
# --------------------------------------------------------------------------- #
def topic_statistics(annotated: pd.DataFrame, top_n: int = 60) -> pd.DataFrame:
    """Count how many reviews mention each topic and how negative they are."""
    counts: Counter = Counter()
    negatives: Counter = Counter()
    for topics, sentiment in zip(annotated["topics"], annotated["sentiment"]):
        for t in set(topics):
            counts[t] += 1
            if sentiment == "negative":
                negatives[t] += 1
    rows = [{"topic": t, "reviews": c, "negative_share": negatives[t] / c} for t, c in counts.most_common(top_n)]
    return pd.DataFrame(rows, columns=["topic", "reviews", "negative_share"])


def cluster_topics(
    client: LLMClient,
    topic_stats: pd.DataFrame,
    n_reviews: int,
    temperature: float,
    max_tokens: int,
    min_themes: int = 4,
    max_themes: int = 8,
) -> ThemeResult:
    if topic_stats.empty:
        raise LLMError("No topics were extracted, so there is nothing to cluster.")
    table = "\n".join(
        f"{r.topic} | {r.reviews} | {r.negative_share:.0%}" for r in topic_stats.itertuples()
    )
    max_themes = max(1, min(max_themes, len(topic_stats)))
    min_themes = max(1, min(min_themes, max_themes))
    return client.chat_json(
        prompts.theme_messages(table, n_reviews, min_themes, max_themes),
        ThemeResult,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def assign_themes(annotated: pd.DataFrame, themes: ThemeResult) -> pd.DataFrame:
    """Map each review's topics to theme names.

    The LLM sometimes forgets a topic or changes its spelling. Such topics are
    matched to the most similar assigned topic (difflib string similarity);
    only if nothing is similar enough do they go to 'Other'.
    """
    import difflib

    topic_to_theme = {t.strip().lower(): th.name for th in themes.themes for t in th.topics}
    known = list(topic_to_theme)
    all_topics = {t for ts in annotated["topics"] for t in ts}
    for t in all_topics - topic_to_theme.keys():
        match = difflib.get_close_matches(t, known, n=1, cutoff=0.6)
        if match:
            topic_to_theme[t] = topic_to_theme[match[0]]
    out = annotated.copy()
    out["themes"] = out["topics"].map(
        lambda ts: sorted({topic_to_theme.get(t, "Other") for t in ts})
    )
    return out


def theme_statistics(annotated: pd.DataFrame, themes: ThemeResult) -> pd.DataFrame:
    """One row per theme: volume, average score, negative share, priority."""
    descriptions = {th.name: th.description for th in themes.themes}
    exploded = annotated[annotated["sentiment"] != "unprocessed"].explode("themes").dropna(subset=["themes"])
    if exploded.empty:
        return pd.DataFrame(columns=["theme", "reviews", "avg_score", "negative_share", "priority", "description"])
    grouped = exploded.groupby("themes").agg(
        reviews=("id", "nunique"),
        avg_score=("score", "mean"),
        negative_share=("sentiment", lambda s: (s == "negative").mean()),
    ).reset_index().rename(columns={"themes": "theme"})
    # Priority = how often x how negative. Used to rank problems in the report.
    grouped["priority"] = grouped["reviews"] * grouped["negative_share"]
    grouped["description"] = grouped["theme"].map(descriptions).fillna("")
    return grouped.sort_values(["priority", "reviews"], ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Step 3 - report
# --------------------------------------------------------------------------- #
def build_report_inputs(annotated: pd.DataFrame, theme_stats: pd.DataFrame) -> tuple[str, str, str]:
    """Compute the facts the report prompt is grounded on (no invented numbers)."""
    done = annotated[annotated["sentiment"] != "unprocessed"]
    total = len(done)
    shares = done["sentiment"].value_counts(normalize=True)
    stats = [
        f"- Reviews analysed: {total}",
        f"- Positive: {shares.get('positive', 0):.0%}, neutral: {shares.get('neutral', 0):.0%}, "
        f"negative: {shares.get('negative', 0):.0%}",
        f"- Average sentiment score (-1..1): {done['score'].mean():.2f}",
    ]
    if done["rating"].notna().any():
        stats.append(f"- Average star rating: {done['rating'].mean():.2f}/5")

    themes = "\n".join(
        f"- {r.theme}: {r.reviews} reviews, {r.negative_share:.0%} negative, avg score {r.avg_score:.2f}. {r.description}"
        for r in theme_stats.itertuples()
    )

    # The most extreme reviews on both sides give the model concrete evidence.
    # Each quote carries the step-1 label and English gist, so the report model
    # does not take sarcasm literally or misread non-English quotes.
    quotes = []
    for _, r in pd.concat([done.nlargest(3, "score"), done.nsmallest(4, "score")]).iterrows():
        quotes.append(f'[{r["sentiment"]}, score {r["score"]:+.2f}] "{r["text"][:250]}" '
                      f'(meaning: {r["summary"]})')
    return "\n".join(stats), themes, "\n".join(quotes)


def generate_report(client: LLMClient, annotated: pd.DataFrame, theme_stats: pd.DataFrame,
                    audience: str, temperature: float, max_tokens: int, product_context: str = "") -> str:
    stats, themes, quotes = build_report_inputs(annotated, theme_stats)
    return client.chat(
        prompts.report_messages(stats, themes, quotes, audience, product_context),
        temperature=temperature,
        max_tokens=max_tokens,
    )


# --------------------------------------------------------------------------- #
# Step 4 - reply drafts
# --------------------------------------------------------------------------- #
def draft_reply(client: LLMClient, review_text: str, brand: str, tone: str,
                policy: str, temperature: float, max_tokens: int) -> str:
    if not review_text.strip():
        raise LLMError("The review text is empty.")
    return client.chat(
        prompts.reply_messages(review_text, brand or "our shop", tone, policy),
        temperature=temperature,
        max_tokens=max_tokens,
    )


# --------------------------------------------------------------------------- #
# Classical baseline - TF-IDF + K-Means (no LLM) for comparison
# --------------------------------------------------------------------------- #
def tfidf_kmeans_baseline(texts: list[str], k: int = 5, top_terms: int = 6) -> pd.DataFrame:
    """Cluster raw review texts by word overlap. Shows why LLM-based themes are
    more meaningful: K-Means only sees words, not meaning or synonyms."""
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer

    if len(texts) < k + 1:
        raise ValueError(f"Need at least {k + 1} reviews for {k} clusters.")
    vectorizer = TfidfVectorizer(stop_words="english", max_features=2000, ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(texts)
    model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(matrix)
    terms = vectorizer.get_feature_names_out()
    rows = []
    for c in range(k):
        top = model.cluster_centers_[c].argsort()[::-1][:top_terms]
        rows.append({
            "cluster": c + 1,
            "reviews": int((model.labels_ == c).sum()),
            "top_terms": ", ".join(terms[i] for i in top),
        })
    return pd.DataFrame(rows).sort_values("reviews", ascending=False)


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def export_csv(annotated: pd.DataFrame) -> bytes:
    out = annotated.copy()
    for col in ("topics", "themes"):
        if col in out:
            out[col] = out[col].map(lambda xs: "; ".join(xs) if isinstance(xs, list) else "")
    return out.to_csv(index=False).encode("utf-8-sig")  # BOM so Excel shows accents correctly


def export_markdown(report: str, theme_stats: pd.DataFrame, themes: ThemeResult | None,
                    settings_note: str) -> bytes:
    parts = ["# Review Analysis Report\n", report or "_No report generated yet._", "\n\n## Theme table\n"]
    if not theme_stats.empty:
        parts.append("| Theme | Reviews | Negative | Avg score |\n|---|---|---|---|")
        for r in theme_stats.itertuples():
            parts.append(f"| {r.theme} | {r.reviews} | {r.negative_share:.0%} | {r.avg_score:.2f} |")
    if themes and themes.reasoning:
        parts.append(f"\n\n## Clustering reasoning (chain-of-thought)\n{themes.reasoning}")
    parts.append(f"\n\n---\n_{settings_note}_\n")
    return "\n".join(parts).encode("utf-8")
