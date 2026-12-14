"""Chat with your PDF - a simple RAG app using Streamlit + Groq (free tier).

How it works:
1. The PDF is read page by page and cut into small text chunks (~1000 characters).
2. For each question, TF-IDF finds the chunks that best match the question.
3. Those chunks + the question are sent to a Groq model, which answers
   using ONLY that text and mentions the page numbers.
"""
import io

import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------- settings
DEFAULT_MODEL = "llama-3.3-70b-versatile"
CHUNK_SIZE = 1000  # characters per chunk
# Groq also lists speech / safety models. These words mark models that are NOT chat models.
NOT_CHAT = ("whisper", "tts", "guard", "orpheus", "playai", "embed")

SYSTEM_PROMPT = (
    "You answer questions using ONLY the PDF excerpts given by the user. "
    "Each excerpt starts with its page number like [Page 3]. "
    "Always mention the page number(s) you used, for example (Page 3). "
    "If the answer is not in the excerpts, reply exactly: "
    "'I could not find the answer in the uploaded PDF.' Never guess."
)

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF")

# ---------------------------------------------------------------- 1. API key
# The key lives in Streamlit secrets (never in the code).
try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    api_key = None

if not api_key:
    st.warning("🔑 The Groq API key is missing. Add `GROQ_API_KEY` in Streamlit "
               "secrets (App settings → Secrets) and reload the app.")
    st.stop()

client = Groq(api_key=api_key)


# ---------------------------------------------------------------- helper functions
@st.cache_data(ttl=3600)  # remember the model list for 1 hour
def get_models(key):
    """Ask Groq which models exist right now and keep only active chat models."""
    models = Groq(api_key=key).models.list().data
    ids = [m.id for m in models
           if getattr(m, "active", True) and not any(w in m.id.lower() for w in NOT_CHAT)]
    return sorted(ids)


@st.cache_data
def read_pdf(file_bytes):
    """Return a list of (page_number, text_chunk) for the whole PDF."""
    reader = PdfReader(io.BytesIO(file_bytes))
    chunks = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())  # tidy up spaces
        for start in range(0, len(text), CHUNK_SIZE):
            piece = text[start:start + CHUNK_SIZE].strip()
            if piece:
                chunks.append((page_no, piece))
    return chunks


def find_best_chunks(question, chunks, k):
    """Rank chunks by TF-IDF similarity to the question and return the top k."""
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        chunk_matrix = vectorizer.fit_transform([text for _, text in chunks])
    except ValueError:  # PDF has no usable words
        return chunks[:k]
    scores = cosine_similarity(vectorizer.transform([question]), chunk_matrix).ravel()
    if scores.max() == 0:  # no word overlap (e.g. "summarise this"): use the start
        return chunks[:k]
    best = scores.argsort()[::-1][:k]
    return [chunks[i] for i in sorted(best)]  # keep them in page order


# ---------------------------------------------------------------- 2. sidebar
with st.sidebar:
    st.header("Settings")
    pdf_file = st.file_uploader("Upload a PDF", type="pdf")

    try:
        model_list = get_models(api_key)
    except Exception:
        model_list = [DEFAULT_MODEL]
        st.caption("⚠️ Could not fetch the model list from Groq. Using the default.")
    default_index = model_list.index(DEFAULT_MODEL) if DEFAULT_MODEL in model_list else 0
    model = st.selectbox("Groq model", model_list, index=default_index)

    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1,
                            help="Low = more factual, high = more creative")
    top_k = st.slider("Text chunks sent to the model", 2, 8, 4)

    if st.button("Clear chat"):
        st.session_state.messages = []

# ---------------------------------------------------------------- 3. read the PDF
if "messages" not in st.session_state:
    st.session_state.messages = []

if pdf_file is None:
    st.info("👈 Upload a PDF in the sidebar to get started.")
    st.stop()

# A new PDF starts a fresh chat
pdf_id = (pdf_file.name, pdf_file.size)
if st.session_state.get("pdf_id") != pdf_id:
    st.session_state.pdf_id = pdf_id
    st.session_state.messages = []

try:
    chunks = read_pdf(pdf_file.getvalue())
except Exception:
    st.error("😕 This PDF could not be read. It may be damaged or password-protected.")
    st.stop()

if not chunks:
    st.error("😕 No readable text found. This PDF may be a scanned image. "
             "Please upload a PDF with selectable text.")
    st.stop()

st.success(f"✅ Loaded **{pdf_file.name}** ({len(chunks)} text chunks). Ask a question below.")

# ---------------------------------------------------------------- 4. chat
# Show the earlier messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Pages used"):
                st.text(msg["sources"])

question = st.chat_input("Ask a question about your PDF")
if question:
    with st.chat_message("user"):
        st.markdown(question)

    # Step A: find the most relevant chunks
    best = find_best_chunks(question, chunks, top_k)
    context = "\n\n".join(f"[Page {p}] {t}" for p, t in best)

    # Step B: build the messages (system rules + last 4 chat turns + new question)
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages[-4:]]
    messages = ([{"role": "system", "content": SYSTEM_PROMPT}] + history +
                [{"role": "user",
                  "content": f"PDF excerpts:\n{context}\n\nQuestion: {question}"}])

    # Step C: ask Groq
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                reply = client.chat.completions.create(
                    model=model, messages=messages, temperature=temperature
                ).choices[0].message.content
        except Exception as e:
            reply = f"⚠️ Groq returned an error: {e}"
        st.markdown(reply)
        with st.expander("Pages used"):
            st.text(context)

    # Save both messages so they stay on screen
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": context})
