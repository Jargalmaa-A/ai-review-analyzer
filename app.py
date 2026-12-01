"""
app.py - Streamlit frontend for the AI Review Analyzer.

Run with:   streamlit run app.py

Tabs:
  1. Data        upload / paste reviews, pick columns, clean
  2. Analyze     run the multi-step LLM pipeline
  3. Insights    charts, themes, CoT reasoning, TF-IDF baseline, report
  4. Replies     draft answers to customers (persona + few-shot)
  5. Prompt Lab  compare prompt techniques and temperatures side by side
  6. Export      CSV / Markdown / JSON downloads
"""

from __future__ import annotations

import json
import os
import time

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import analysis
import prompts
from llm import (LLMClient, LLMError, LLMSettings, UsageTracker, is_reasoning_model,
                 list_chat_models)

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
st.set_page_config(page_title="AI Review Analyzer", page_icon="🔎", layout="wide")

SAMPLE_FILE = os.path.join(os.path.dirname(__file__), "sample_reviews.csv")

# Recommended per-step parameters. Each step has a different goal, so a single
# temperature for everything would be a compromise (see README "Design decisions").
STEP_DEFAULTS = {
    "annotation": {"temperature": 0.0, "max_tokens": 2048},  # deterministic labels
    "clustering": {"temperature": 0.2, "max_tokens": 1500},  # stable grouping
    "report":     {"temperature": 0.4, "max_tokens": 1200},  # fluent but factual
    "reply":      {"temperature": 0.7, "max_tokens": 600},   # varied, human-sounding
}


@st.cache_data(ttl=3600, show_spinner=False)
def cached_models(key: str) -> list[str]:
    """Ask Groq once an hour which models exist (they retire models regularly)."""
    return list_chat_models(key)

# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
for key, default in {
    "reviews": None,         # cleaned input table
    "annotated": None,       # table after the pipeline
    "themes": None,          # ThemeResult
    "theme_stats": None,     # DataFrame
    "report": "",
    "errors": [],
    "replies": {},           # review id -> reply text
    "tracker": UsageTracker(),
    "lab_results": {},
}.items():
    st.session_state.setdefault(key, default)


def reset_results() -> None:
    """Called whenever the input data changes so stale results never show."""
    for key in ("annotated", "themes", "theme_stats"):
        st.session_state[key] = None
    st.session_state.report = ""
    st.session_state.errors = []
    st.session_state.replies = {}


# --------------------------------------------------------------------------- #
# Sidebar - API key and generation parameters
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Settings")
    env_key = os.getenv("GROQ_API_KEY", "")
    typed_key = st.text_input(
        "Groq API key", type="password",
        help="Free key: https://console.groq.com/keys . Or put GROQ_API_KEY in a .env file.",
        placeholder="loaded from .env" if env_key else "gsk_...",
    )
    api_key = typed_key or env_key
    st.caption("🔑 Key loaded from .env" if env_key and not typed_key else
               ("🔑 Using the key typed above" if typed_key else "⚠️ No API key yet"))

    model = st.selectbox("Model", cached_models(api_key),
                         help="gpt-oss-120b = best quality; gpt-oss-20b / qwen = faster. "
                              "List is loaded live from Groq.")
    reasoning_effort = "low"
    if is_reasoning_model(model):
        reasoning_effort = st.select_slider(
            "Reasoning effort", ["low", "medium", "high"], value="low",
            help="How long the model 'thinks' before answering. Higher = slower, more tokens.")
    top_p = st.slider("top_p (nucleus sampling)", 0.1, 1.0, 1.0, 0.05,
                      help="Only the most likely tokens whose probabilities add up to top_p are considered.")

    st.subheader("Per-step parameters")
    step_params: dict[str, dict] = {}
    labels = {"annotation": "1 · Annotation", "clustering": "2 · Theme clustering",
              "report": "3 · Report", "reply": "4 · Replies"}
    for step, defaults in STEP_DEFAULTS.items():
        with st.expander(labels[step]):
            step_params[step] = {
                "temperature": st.slider("temperature", 0.0, 1.5, defaults["temperature"], 0.1, key=f"t_{step}"),
                "max_tokens": st.number_input("max_tokens", 64, 8000, defaults["max_tokens"], 64, key=f"m_{step}"),
            }
    batch_size = st.slider("Reviews per API call (batch size)", 1, 25, 10,
                           help="Bigger batches = fewer calls (rate limit), but longer answers.")

    st.divider()
    usage_box = st.empty()  # filled at the end of the script, after any API calls


def get_client() -> LLMClient | None:
    """Create a client, or show a friendly error and return None."""
    try:
        return LLMClient(LLMSettings(api_key=api_key, model=model, top_p=top_p,
                                     reasoning_effort=reasoning_effort),
                         tracker=st.session_state.tracker)
    except LLMError as exc:
        st.error(str(exc))
        return None


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("🔎 AI Review Analyzer")
st.write(
    "Turn a pile of customer reviews into **sentiment labels, themes, a management "
    "report and reply drafts** - powered by an LLM on Groq."
)

tab_data, tab_run, tab_insights, tab_replies, tab_lab, tab_export = st.tabs(
    ["1 · Data", "2 · Analyze", "3 · Insights", "4 · Replies", "5 · Prompt Lab", "6 · Export"]
)

# --------------------------------------------------------------------------- #
# 1. DATA
# --------------------------------------------------------------------------- #
with tab_data:
    st.subheader("Load reviews")
    source = st.radio("Source", ["Sample dataset", "Upload file", "Paste text"], horizontal=True)

    raw_df: pd.DataFrame | None = None
    try:
        if source == "Sample dataset":
            raw_df = pd.read_csv(SAMPLE_FILE)
            st.caption("30 fictional reviews of wireless earbuds from an online shop (incl. Hungarian and German ones).")
        elif source == "Upload file":
            uploaded = st.file_uploader("CSV (one review per row) or TXT (one review per line)", type=["csv", "txt"])
            if uploaded is not None:
                raw_df = analysis.read_uploaded_file(uploaded.name, uploaded.getvalue())
        else:
            pasted = st.text_area("One review per line", height=200)
            if pasted.strip():
                raw_df = pd.DataFrame({"review": [l for l in pasted.splitlines() if l.strip()]})
    except (ValueError, OSError) as exc:
        st.error(f"Could not load the data: {exc}")

    if raw_df is not None:
        if raw_df.empty or len(raw_df.columns) == 0:
            st.warning("The data contains no rows.")
        else:
            cols = list(raw_df.columns)
            guess_text = analysis.guess_column(cols, analysis.TEXT_COLUMN_HINTS) or cols[0]
            guess_rating = analysis.guess_column(cols, analysis.RATING_COLUMN_HINTS)
            c1, c2 = st.columns(2)
            text_col = c1.selectbox("Column with the review text", cols, index=cols.index(guess_text))
            rating_options = ["(none)"] + cols
            rating_col = c2.selectbox("Star rating column (optional)", rating_options,
                                      index=rating_options.index(guess_rating) if guess_rating else 0)
            st.text_input("Product / shop context (optional, improves the prompts)",
                          key="product_context",
                          placeholder="e.g. AuroraBuds Pro wireless earbuds, 89 EUR, sold in our webshop")

            if st.button("✅ Use these reviews", type="primary"):
                cleaned, notes = analysis.prepare_reviews(
                    raw_df, text_col, None if rating_col == "(none)" else rating_col)
                if cleaned.empty:
                    st.error("No usable reviews after cleaning (all rows empty or too short).")
                else:
                    st.session_state.reviews = cleaned
                    reset_results()
                    st.success(f"{len(cleaned)} reviews ready. Go to **2 · Analyze**.")
                    for note in notes:
                        st.info(note)
            st.dataframe(raw_df.head(50), width="stretch")

# --------------------------------------------------------------------------- #
# 2. ANALYZE - the multi-step pipeline
# --------------------------------------------------------------------------- #
with tab_run:
    st.subheader("Run the analysis pipeline")
    st.markdown(
        "1. **Annotate** each review: sentiment, score, topics, English gist *(few-shot + JSON)*\n"
        "2. **Cluster** topics into themes *(chain-of-thought + JSON)*\n"
        "3. **Aggregate** statistics per theme *(pandas, no LLM)*\n"
        "4. **Write** an insight report for the chosen audience *(role + template)*"
    )
    reviews = st.session_state.reviews
    if reviews is None:
        st.info("Load some reviews in **1 · Data** first.")
    else:
        n_calls = -(-len(reviews) // batch_size) + 2
        st.write(f"**{len(reviews)} reviews** loaded · about **{n_calls} API calls** with batch size {batch_size}.")
        c1, c2 = st.columns(2)
        audience = c1.selectbox("Report audience", list(prompts.AUDIENCES))
        n_themes = c2.slider("Number of themes (min-max)", 2, 12, (4, 8))

        if st.button("🚀 Run analysis", type="primary"):
            client = get_client()
            if client:
                reset_results()
                context = st.session_state.get("product_context", "")
                started = time.time()
                try:
                    with st.status("Running pipeline...", expanded=True) as status:
                        bar = st.progress(0.0)

                        st.write("Step 1/4 - annotating reviews")
                        annotated, errors = analysis.annotate_reviews(
                            client, reviews, batch_size,
                            product_context=context,
                            progress=lambda p, msg: bar.progress(p, text=msg),
                            **step_params["annotation"],
                        )
                        st.session_state.errors = errors
                        ok = annotated[annotated["sentiment"] != "unprocessed"]
                        if ok.empty:
                            raise LLMError("No review could be annotated. See the errors below.")

                        st.write("Step 2/4 - clustering topics into themes")
                        topic_stats = analysis.topic_statistics(ok)
                        themes = analysis.cluster_topics(
                            client, topic_stats, len(ok),
                            min_themes=n_themes[0], max_themes=n_themes[1],
                            **step_params["clustering"],
                        )
                        annotated = analysis.assign_themes(annotated, themes)

                        st.write("Step 3/4 - computing statistics")
                        theme_stats = analysis.theme_statistics(annotated, themes)

                        # Save intermediate results now: if the report fails, the
                        # user still keeps the expensive annotation work.
                        st.session_state.annotated = annotated
                        st.session_state.themes = themes
                        st.session_state.theme_stats = theme_stats

                        st.write("Step 4/4 - writing the report")
                        st.session_state.report = analysis.generate_report(
                            client, annotated, theme_stats, audience,
                            product_context=context, **step_params["report"],
                        )
                        status.update(label=f"Done in {time.time() - started:.1f}s ✅", state="complete")
                    st.success("Analysis complete - open **3 · Insights**.")
                except LLMError as exc:
                    st.error(f"Pipeline stopped: {exc}")
                    if st.session_state.annotated is not None:
                        st.info("Partial results (annotations / themes) were kept and are shown in Insights.")
                except Exception as exc:  # last-resort guard so the app never crashes
                    st.exception(exc)

        for err in st.session_state.errors:
            st.warning(err)

# --------------------------------------------------------------------------- #
# 3. INSIGHTS
# --------------------------------------------------------------------------- #
with tab_insights:
    annotated = st.session_state.annotated
    if annotated is None:
        st.info("Run the analysis first.")
    else:
        done = annotated[annotated["sentiment"] != "unprocessed"]
        shares = done["sentiment"].value_counts(normalize=True)
        m = st.columns(4)
        m[0].metric("Reviews analysed", len(done))
        m[1].metric("Positive", f"{shares.get('positive', 0):.0%}")
        m[2].metric("Negative", f"{shares.get('negative', 0):.0%}")
        m[3].metric("Avg. sentiment score", f"{done['score'].mean():+.2f}")

        theme_stats: pd.DataFrame = st.session_state.theme_stats
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Sentiment distribution**")
            st.bar_chart(done["sentiment"].value_counts())
        with c2:
            st.markdown("**Reviews per theme**")
            if theme_stats is not None and not theme_stats.empty:
                st.bar_chart(theme_stats.set_index("theme")["reviews"])

        if theme_stats is not None and not theme_stats.empty:
            st.markdown("**Themes ranked by priority** (= reviews × negative share)")
            st.dataframe(
                theme_stats, width="stretch", hide_index=True,
                column_config={
                    "negative_share": st.column_config.ProgressColumn("negative", format="%.0f%%", min_value=0, max_value=1),
                    "avg_score": st.column_config.NumberColumn("avg score", format="%.2f"),
                    "priority": st.column_config.NumberColumn(format="%.1f"),
                },
            )
        themes = st.session_state.themes
        if themes is not None and themes.reasoning:
            with st.expander("🧠 Model's chain-of-thought for the clustering"):
                st.write(themes.reasoning)
                st.json({th.name: th.topics for th in themes.themes})

        if done["rating"].notna().any():
            with st.expander("⭐ Star rating vs. AI sentiment score"):
                st.caption("A good sanity check: the two should correlate. Outliers are often sarcastic reviews.")
                st.scatter_chart(done, x="rating", y="score")
                st.write(f"Correlation: **{done['rating'].corr(done['score']):.2f}**")

        with st.expander("🔬 Baseline: TF-IDF + K-Means (classical ML, no LLM)"):
            st.caption("Clusters by shared words only. Compare with the LLM themes above: "
                       "it cannot merge synonyms, understand other languages or tell praise from complaints.")
            k = st.slider("k (clusters)", 2, 10, 5)
            try:
                st.dataframe(analysis.tfidf_kmeans_baseline(done["text"].tolist(), k),
                             hide_index=True, width="stretch")
            except ValueError as exc:
                st.warning(str(exc))

        st.markdown("**Annotated reviews**")
        filt = st.multiselect("Filter by sentiment", ["positive", "neutral", "negative", "unprocessed"],
                              default=["positive", "neutral", "negative", "unprocessed"])
        st.dataframe(annotated[annotated["sentiment"].isin(filt)], width="stretch", hide_index=True)

        st.divider()
        if st.session_state.report:
            st.markdown(st.session_state.report)
        else:
            st.info("No report yet (the last step failed or was not run).")

# --------------------------------------------------------------------------- #
# 4. REPLIES
# --------------------------------------------------------------------------- #
with tab_replies:
    st.subheader("Draft replies to customers")
    st.caption("Persona prompt (brand voice + tone) with few-shot examples. Higher temperature = more varied wording.")
    c1, c2 = st.columns(2)
    brand = c1.text_input("Brand name", "AuroraSound")
    tone = c2.selectbox("Tone", list(prompts.TONES))
    policy = st.text_input("Company policy the reply must respect (optional)",
                           "2-year warranty; free replacement for defects reported within 30 days.")

    annotated = st.session_state.annotated
    if annotated is None:
        st.info("Run the analysis to pick reviews from your data - or write one below.")
        candidates = pd.DataFrame(columns=["id", "text", "sentiment"])
    else:
        only_neg = st.checkbox("Show negative reviews only", value=True)
        candidates = annotated[annotated["sentiment"] == "negative"] if only_neg else annotated

    options = {f"#{r.id} · {r.text[:90]}": r.text for r in candidates.itertuples()}
    options["✏️ Custom review..."] = ""
    choice = st.selectbox("Review", list(options))
    review_text = st.text_area("Review text", options[choice], height=100)

    if st.button("✍️ Draft reply", type="primary"):
        if not review_text.strip():
            st.warning("Please enter a review first.")
        elif client := get_client():
            try:
                with st.spinner("Writing..."):
                    reply = analysis.draft_reply(client, review_text, brand, tone, policy, **step_params["reply"])
                st.session_state.replies[choice] = {"review": review_text, "reply": reply, "tone": tone}
            except LLMError as exc:
                st.error(str(exc))

    for label, item in reversed(list(st.session_state.replies.items())):
        with st.container(border=True):
            st.caption(f"{label[:80]} · {item['tone']}")
            st.write(item["reply"])

# --------------------------------------------------------------------------- #
# 5. PROMPT LAB - experimentation with techniques and parameters
# --------------------------------------------------------------------------- #
with tab_lab:
    st.subheader("Prompt Lab: same task, different techniques")
    st.caption("Classify ONE review with four prompting techniques and compare answer, latency and tokens. "
               "Tricky reviews (sarcasm, mixed opinions) show the differences best.")
    examples = [
        "Oh fantastic, the battery lasts a whole 40 minutes. Truly revolutionary.",
        "The sound is great and delivery was quick, but the app crashes constantly and support never replied.",
        "Nem rossz, de a tok két hét után eltört.",
        "It's fine I guess. Does what it says.",
    ]
    lab_review = st.selectbox("Example review", examples + ["✏️ Custom..."])
    if lab_review == "✏️ Custom...":
        lab_review = st.text_input("Your review", "")
    techniques = st.multiselect("Techniques", list(prompts.LAB_TECHNIQUES), default=list(prompts.LAB_TECHNIQUES))
    lab_temp = st.slider("Temperature for this experiment", 0.0, 1.5, 0.0, 0.1, key="lab_temp")

    if st.button("🧪 Compare techniques", type="primary"):
        if not lab_review.strip():
            st.warning("Enter a review first.")
        elif client := get_client():
            results = {}
            for name in techniques:
                tokens_before = client.tracker.total_tokens
                t0 = time.time()
                try:
                    answer = client.chat(prompts.LAB_TECHNIQUES[name](lab_review),
                                         temperature=lab_temp, max_tokens=1000,
                                         json_mode=(name == "Role + JSON"))
                except LLMError as exc:
                    answer = f"⚠️ {exc}"
                results[name] = {"answer": answer, "seconds": time.time() - t0,
                                 "tokens": client.tracker.total_tokens - tokens_before}
            st.session_state.lab_results = results

    if st.session_state.lab_results:
        cols = st.columns(len(st.session_state.lab_results))
        for col, (name, res) in zip(cols, st.session_state.lab_results.items()):
            with col:
                st.markdown(f"**{name}**")
                st.caption(f"{res['seconds']:.2f}s · {res['tokens']} tokens")
                st.write(res["answer"])

    st.divider()
    st.subheader("Temperature experiment")
    st.caption("The same reply prompt at three temperatures: low = repeatable, high = creative but riskier.")
    temp_review = st.text_input("Review to reply to", "The left earbud stopped charging after 3 weeks. Not happy.")
    if st.button("🌡️ Run at 0.0 / 0.7 / 1.3"):
        if not temp_review.strip():
            st.warning("Enter a review first.")
        elif client := get_client():
            cols = st.columns(3)
            for col, t in zip(cols, (0.0, 0.7, 1.3)):
                with col:
                    st.markdown(f"**temperature = {t}**")
                    try:
                        st.write(analysis.draft_reply(client, temp_review, brand, tone, policy,
                                                      temperature=t, max_tokens=600))
                    except LLMError as exc:
                        st.error(str(exc))

# --------------------------------------------------------------------------- #
# 6. EXPORT
# --------------------------------------------------------------------------- #
with tab_export:
    st.subheader("Export results")
    annotated = st.session_state.annotated
    if annotated is None:
        st.info("Nothing to export yet.")
    else:
        theme_stats = st.session_state.theme_stats if st.session_state.theme_stats is not None else pd.DataFrame()
        note = (f"Generated with {model} via Groq · top_p={top_p} · "
                + ", ".join(f"{k}: T={v['temperature']}" for k, v in step_params.items()))
        c1, c2, c3 = st.columns(3)
        c1.download_button("📄 Annotated reviews (CSV)", analysis.export_csv(annotated),
                           "reviews_annotated.csv", "text/csv")
        c2.download_button("📝 Report (Markdown)",
                           analysis.export_markdown(st.session_state.report, theme_stats,
                                                    st.session_state.themes, note),
                           "review_report.md", "text/markdown")
        if st.session_state.themes is not None:
            c3.download_button("🧩 Themes (JSON)",
                               json.dumps(st.session_state.themes.model_dump(), indent=2, ensure_ascii=False),
                               "themes.json", "application/json")
        if st.session_state.replies:
            replies_df = pd.DataFrame(st.session_state.replies.values())
            st.download_button("💬 Reply drafts (CSV)", replies_df.to_csv(index=False).encode("utf-8-sig"),
                               "reply_drafts.csv", "text/csv")

# --------------------------------------------------------------------------- #
# Sidebar usage counters - drawn last so they include the calls of this run
# --------------------------------------------------------------------------- #
with usage_box.container():
    tracker: UsageTracker = st.session_state.tracker
    c1, c2 = st.columns(2)
    c1.metric("API calls", tracker.calls)
    c2.metric("Tokens", f"{tracker.total_tokens:,}")
    if tracker.retries:
        st.caption(f"↻ {tracker.retries} automatic retries so far")
