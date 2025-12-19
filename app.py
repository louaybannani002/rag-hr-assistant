import os
import base64   # 👈 NEW
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
from sentence_transformers import CrossEncoder
import chromadb
from chromadb.config import Settings

# ---------------- SETTINGS ----------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("Missing OPENAI_API_KEY in .env")

client = OpenAI(api_key=OPENAI_API_KEY)

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4.1-mini"
DATASET_DIR = "dataset(RAG)"
DB_DIR = "chroma_db"

TOP_K_RECALL = 20
TOP_K_FINAL = 4

# Ensure DB directory exists
os.makedirs(DB_DIR, exist_ok=True)

# Persistent ChromaDB client
chroma_client = chromadb.PersistentClient(
    path=DB_DIR,
    settings=Settings(anonymized_telemetry=False),
)

collection = chroma_client.get_or_create_collection(
    name="hr_documents",
    metadata={"hnsw:space": "cosine"}
)

# ------------------ BACKGROUND HELPER (NEW) ------------------

def set_background(image_path: str):
    """
    Set a full-page background image using base64 + CSS.
    """
    if not os.path.exists(image_path):
        # If the image doesn't exist, do nothing to avoid errors.
        return

    with open(image_path, "rb") as img_file:
        encoded = base64.b64encode(img_file.read()).decode()

    css = f"""
    <style>
    .stApp {{
        background-image: url("data:image/png;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}

    /* Optional glassmorphism for main container (so text stays readable) */
    .stApp > div {{
        background-color: rgba(255, 255, 255, 0.80);
        border-radius: 12px;
        padding: 10px;
        backdrop-filter: blur(4px);
    }}

    /* Sidebar background */
    [data-testid="stSidebar"] {{
        background-image: url("data:image/png;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# ------------------ UTILITIES ------------------

def extract_pdf(source):
    """Extract text from a PDF using PyPDF."""
    reader = PdfReader(source)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    return text


def chunk_text(text, size=1000, overlap=200):
    """Chunk large text into overlapping segments."""
    chunks = []
    clean = text.replace("\n", " ")
    start = 0
    while start < len(clean):
        chunk = clean[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def embed(texts):
    """Create normalized OpenAI embeddings."""
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    vectors = [np.array(d.embedding, dtype=np.float32) for d in resp.data]
    norm_vectors = [v / (np.linalg.norm(v) + 1e-9) for v in vectors]
    return norm_vectors


# ------------------ INITIAL INDEXING (dataset folder) ------------------

@st.cache_resource
def initialize_database():
    """Index files from dataset(RAG) on first run."""
    existing = collection.get(limit=1)
    if existing["ids"]:
        return

    if not os.path.isdir(DATASET_DIR):
        return

    for fname in os.listdir(DATASET_DIR):
        path = os.path.join(DATASET_DIR, fname)
        if not os.path.isfile(path):
            continue

        # Extract text
        try:
            if fname.lower().endswith(".txt"):
                with open(path, "r", encoding="utf-8") as f:
                    raw = f.read()
            elif fname.lower().endswith(".pdf"):
                raw = extract_pdf(path)
            else:
                continue
        except Exception:
            continue

        raw = raw.strip()
        if len(raw) < 20:
            continue

        chunks = chunk_text(raw)
        vectors = embed(chunks)

        ids = [f"{fname}::chunk_{i}" for i in range(len(chunks))]
        metas = [{"source": fname, "chunk_id": i} for i in range(len(chunks))]

        collection.add(
            ids=ids,
            embeddings=[v.tolist() for v in vectors],
            documents=chunks,
            metadatas=metas,
        )


# ------------------ ROBUST PDF UPLOAD ------------------

def add_uploaded_document(file):
    """Robust ingestion with fallback extraction, validation & DB verification."""

    filename = file.name
    st.info(f"📥 Fichier détecté : {filename}")

    # 1) Extract text
    raw = ""

    try:
        if filename.lower().endswith(".txt"):
            raw = file.read().decode("utf-8", errors="ignore")

        elif filename.lower().endswith(".pdf"):
            # Primary extractor
            try:
                raw = extract_pdf(file)
            except:
                raw = ""

            # Fallback – retry extraction
            if not raw.strip():
                try:
                    file.seek(0)
                    reader = PdfReader(file)
                    raw = "\n".join([(p.extract_text() or "") for p in reader.pages])
                except:
                    pass

        else:
            st.error("❌ Format non supporté.")
            return

    except Exception as e:
        st.error(f"❌ Erreur extraction : {e}")
        return

    # Validate text
    raw = raw.strip()
    if len(raw) < 20:
        st.error("❌ Impossible d'extraire du texte utile du PDF.")
        return

    st.success(f"✅ Texte extrait : {len(raw)} caractères")

    # 2) Chunking
    chunks = chunk_text(raw)
    if not chunks:
        st.error("❌ Aucune chunk générée.")
        return

    st.info(f"📄 {len(chunks)} chunks générés.")

    # 3) Embeddings
    try:
        vectors = embed(chunks)
    except Exception as e:
        st.error(f"❌ Erreur embeddings : {e}")
        return

    # 4) Save to ChromaDB
    ids = [f"uploaded::{filename}::chunk_{i}" for i in range(len(chunks))]
    metas = [{"source": filename, "chunk_id": i} for i in range(len(chunks))]

    try:
        collection.add(
            ids=ids,
            embeddings=[v.tolist() for v in vectors],
            documents=chunks,
            metadatas=metas,
        )
    except Exception as e:
        st.error(f"❌ Erreur ajout Chroma : {e}")
        return

    # 5) Verification
    verify = collection.get(ids=[ids[0]], include=["documents"])
    if not verify["documents"]:
        st.error("❌ L'insertion n'a pas été confirmée !")
        return

    st.success(f"🎉 {len(chunks)} chunks du fichier « {filename} » ont été enregistrés dans ChromaDB.")


# ------------------ RETRIEVAL ------------------

@st.cache_resource
def load_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def retrieve(question, source_filter=None):
    q_vec = embed([question])[0]

    query_params = {
        "query_embeddings": [q_vec.tolist()],
        "n_results": TOP_K_RECALL
    }

    if source_filter and source_filter != "Tous les documents":
        query_params["where"] = {"source": {"$eq": source_filter}}

    res = collection.query(**query_params)

    if not res["documents"]:
        return []

    output = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        output.append({
            "chunk": doc,
            "title": meta.get("source", "Unknown"),
            "cosine_score": 1 - float(dist)
        })

    return output


def rerank(question, retrieved):
    if not retrieved:
        return []

    reranker = load_reranker()
    pairs = [(question, r["chunk"]) for r in retrieved]
    scores = reranker.predict(pairs)

    for r, s in zip(retrieved, scores):
        r["rerank_score"] = float(s)

    return sorted(retrieved, key=lambda x: x["rerank_score"], reverse=True)[:TOP_K_FINAL]


# ------------------ GENERATION ------------------

def generate_answer(question, context_chunks):
    if not context_chunks:
        return "Je n'ai trouvé aucun passage pertinent dans les documents."

    context = "\n\n".join(
        f"[{i+1}] ({c['title']}) {c['chunk']}"
        for i, c in enumerate(context_chunks)
    )

    prompt = f"""
Tu es un assistant RH. Tu dois répondre UNIQUEMENT à partir du contexte.

Contexte :
{context}

Question :
{question}

Si l'information n'est pas présente, dis-le clairement.
"""

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )

    return resp.choices[0].message.content.strip()


# ------------------ STREAMLIT UI ------------------

def main():
    st.set_page_config(page_title="Assistant RH (RAG + ChromaDB)", page_icon="📄")

    # 🔥 Set background image (make sure the file exists at this path)
    set_background("assets/background.jpg")

    st.title("📄 Assistant RH — RAG (ChromaDB + BERT reranker)")

    initialize_database()

    # -------- Sidebar: upload + doc list ----------
    st.sidebar.header("📤 Ajouter un document")
    uploaded_file = st.sidebar.file_uploader("PDF ou TXT", type=["pdf", "txt"])
    if uploaded_file:
        add_uploaded_document(uploaded_file)

    st.sidebar.subheader("📄 Documents indexés")

    # list sources
    docs_preview = collection.get(include=["metadatas"], limit=5000)
    seen = sorted({m["source"] for m in docs_preview["metadatas"]})

    source_choice = st.sidebar.selectbox(
        "Limiter la recherche à :", ["Tous les documents"] + seen
    )

    # -------- Main question ----------
    question = st.text_area("💬 Posez votre question :", height=80)

    if st.button("Obtenir une réponse") and question.strip():
        retrieved = retrieve(question, source_filter=source_choice)
        top = rerank(question, retrieved)
        answer = generate_answer(question, top)

        st.subheader("🟦 Réponse")
        st.write(answer)

        with st.expander("📚 Contexte utilisé"):
            for c in top:
                st.markdown(f"**{c['title']}** — Cosine {c['cosine_score']:.3f} — Rerank {c['rerank_score']:.3f}")
                st.write(c["chunk"])
                st.markdown("---")


if __name__ == "__main__":
    main()
