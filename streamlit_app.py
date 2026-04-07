import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from google.genai import Client
import os
from dotenv import load_dotenv

# -----------------------------
# LOAD API
# -----------------------------
load_dotenv()
client = Client(api_key=os.getenv("GEMINI_API_KEY"))

# -----------------------------
# CACHE MODELS
# -----------------------------
@st.cache_resource
def load_embed():
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_resource
def load_data():
    index = faiss.read_index("medical_index.faiss")
    with open("chunks.txt", "r", encoding="utf-8") as f:
        chunks = f.read().split("\n---\n")
    return index, chunks

embed_model = load_embed()
index, chunks = load_data()

# -----------------------------
# RETRIEVE
# -----------------------------
def retrieve(query, top_k=8):
    query = "symptoms treatment disease " + query

    vec = embed_model.encode([query])
    D, I = index.search(np.array(vec), top_k)

    results = []
    for i in I[0]:
        if i < len(chunks):
            results.append(chunks[i])

    return results[:5]

# -----------------------------
# SAFE RESPONSE EXTRACTOR
# -----------------------------
def extract_text(response):
    try:
        # normal case
        if hasattr(response, "text") and response.text:
            return response.text

        # fallback
        return response.candidates[0].content.parts[0].text
    except:
        return None

# -----------------------------
# GENERATE
# -----------------------------
def generate(context, query):
    context = " ".join(context)[:2000]

    prompt = f"""
You are a simple medical assistant.

- Give only 4 to 5 bullet points
- Use simple English
- No technical words

Question: {query}

Context:
{context}

Answer:
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        text = extract_text(response)

        if text:
            return text

        return "⚠️ No response from AI"

    except Exception as e:
        return f"⚠️ Error: {str(e)}"

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.set_page_config(page_title="Medical AI", layout="centered")

st.title("🩺 Medical AI Assistant")

# chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# display chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# input
user_input = st.chat_input("Ask your health question...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    # retrieval
    context = retrieve(user_input)

    # generation
    answer = generate(context, user_input)

    # clean output
    answer = "\n".join(answer.split("\n")[:6])

    st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.chat_message("assistant"):
        st.markdown(answer)