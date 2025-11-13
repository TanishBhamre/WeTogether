import os
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI
import textwrap

# ---------- CONFIG ----------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.warning("⚠️ Please set your OPENAI_API_KEY as an environment variable before running.")
client = OpenAI(api_key=OPENAI_API_KEY)

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o"

# ---------- HELPERS ----------
@st.cache_data
def load_travel_csv(path="travel_data.csv"):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if "content" not in df.columns:
        df["content"] = df.astype(str).agg(" | ".join, axis=1)
    return df

@st.cache_data
def embed_texts(texts):
    embeddings = []
    BATCH = 20
    for i in range(0, len(texts), BATCH):
        batch = texts[i: i + BATCH]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        embeddings.extend([d.embedding for d in response.data])
    return np.array(embeddings)

@st.cache_data
def build_local_index(df):
    docs = df["content"].tolist()
    embs = embed_texts(docs)
    return embs, docs, df

def semantic_search(query, embs, docs, top_k=5):
    q_emb = embed_texts([query])[0].reshape(1, -1)
    sims = cosine_similarity(q_emb, embs)[0]
    idxs = np.argsort(sims)[::-1][:top_k]
    results = [{"score": float(sims[i]), "text": docs[i], "idx": int(i)} for i in idxs]
    return results

def build_prompt_with_docs(user_request, retrieved_docs):
    header = (
        "You are an expert travel planner. Use the factual snippets provided (each labeled) "
        "to produce a realistic, budget-aware, and engaging day-by-day itinerary. Include:\n"
        "- Morning / Afternoon / Evening activities\n"
        "- Rough cost estimates\n"
        "- Transport suggestions and approximate travel times\n"
        "- Local tips (food, safety, packing)\n"
    )
    docs_text = "\n\n".join([f"SNIPPET {i+1}:\n{d['text']}" for i, d in enumerate(retrieved_docs)])
    prompt = f"{header}\n\nFACTS:\n{docs_text}\n\nUSER REQUEST:\n{user_request}\n\nNow produce the itinerary in clear, numbered bullet form."
    return prompt

def call_chat_completion(prompt, system="You are a helpful travel assistant."):
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        max_tokens=900,
        temperature=0.7,
    )
    return response.choices[0].message.content

# ---------- STREAMLIT UI ----------
st.set_page_config(page_title="WeTogether Travel AI — Planner MVP", layout="wide")
st.title("🌍 WeTogether — Travel AI Planner (MVP)")
st.markdown("Plan smart, budget-friendly trips with AI. *(RAG + LLM powered)*")

# Sidebar: Data Upload & Settings
with st.sidebar:
    st.header("🧭 Setup / Data")
    uploaded = st.file_uploader(
        "Upload your travel CSV (optional) — columns: content, city, price_estimate",
        type=["csv"],
    )
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.success(f"✅ Loaded {len(df)} rows from uploaded file.")
        df.to_csv("travel_data.csv", index=False)
        st.caption("Saved locally as travel_data.csv")
    else:
        df = load_travel_csv("travel_data.csv")
        if df is None:
            st.info("No local travel_data.csv found. Upload your dataset or use LLM-only mode.")
        else:
            st.success(f"📂 Loaded local travel_data.csv with {len(df)} rows.")

    use_rag = st.checkbox("Enable RAG (use dataset to ground answers)", value=True)
    top_k = st.slider("RAG: Top K snippets to retrieve", 1, 10, 4)

# ---------- MAIN AREA ----------
st.subheader("🗺️ Ask or Plan Your Trip")
user_input = st.text_area(
    "Describe your travel plan or question (optional if using suggestions):",
    height=120,
    placeholder="e.g. Plan a 3-day budget trip to Manali from Mumbai under ₹10,000",
)

col1, col2 = st.columns([1, 1])
with col1:
    mode = st.radio("Mode", ["RAG + LLM (recommended)", "LLM only"], index=0)
with col2:
    btn = st.button("✨ Generate Plan / Suggest Trips")

# ---------- AI Trip Suggestions + Selection ----------
if df is not None and not df.empty:
    st.subheader("✈️ AI Suggested Trips")
    # Suggest unique cities (can enhance with AI later)
    suggested_cities = df["city"].unique()[:5].tolist()
    selected_city = st.selectbox("Select a suggested trip:", suggested_cities)

    if st.button("📅 Generate Full Itinerary for Selected Trip"):
        st.info(f"Generating itinerary for {selected_city}...")
        city_df = df[df["city"] == selected_city]
        embs, docs, _ = build_local_index(city_df)
        retrieved = semantic_search(selected_city, embs, docs, top_k=top_k)
        prompt = build_prompt_with_docs(selected_city, retrieved)
        with st.spinner("Calling AI with contextual data..."):
            itinerary = call_chat_completion(prompt)
        st.markdown(f"### 🗓️ Full Itinerary for {selected_city}")
        st.write(itinerary)

# ---------- User Input Mode ----------
if btn and user_input.strip():
    if not OPENAI_API_KEY:
        st.error("❌ OPENAI_API_KEY not set. Please set it before running.")
    else:
        # --- LLM Only Mode ---
        if mode == "LLM only" or (mode == "RAG + LLM (recommended)" and (df is None or df.empty)):
            st.info("Calling LLM directly (no RAG context used).")
            prompt = (
                f"You are a travel planner. {user_input}\n"
                "Give a realistic day-by-day itinerary with estimated costs, transport, and travel tips."
            )
            with st.spinner("Generating itinerary..."):
                out = call_chat_completion(prompt)
            st.markdown("### 🧳 Result")
            st.write(out)
        # --- RAG Mode ---
        else:
            st.info("Performing semantic search on dataset...")
            with st.spinner("Building index and retrieving top snippets..."):
                embs, docs, df2 = build_local_index(df)
                retrieved = semantic_search(user_input, embs, docs, top_k=top_k)

            st.markdown("#### 🔍 Retrieved Snippets (Context Used):")
            for i, r in enumerate(retrieved):
                st.markdown(f"**Snippet {i+1}** (score: {r['score']:.3f}) — {textwrap.shorten(r['text'], width=300)}")

            prompt = build_prompt_with_docs(user_input, retrieved)
            with st.spinner("Calling AI with contextual data..."):
                out = call_chat_completion(prompt)

            st.markdown("### 🗓️ Generated Itinerary")
            st.write(out)

            # Save session
            if "chats" not in st.session_state:
                st.session_state["chats"] = []
            st.session_state["chats"].append({"query": user_input, "result": out})

# ---------- Past Chats ----------
if "chats" in st.session_state and st.session_state["chats"]:
    st.markdown("---")
    st.markdown("## 🕘 Recent Results")
    for i, c in enumerate(reversed(st.session_state["chats"][-5:])):
        st.markdown(f"**Q:** {c['query']}")
        st.markdown(f"**A:** {c['result']}")
