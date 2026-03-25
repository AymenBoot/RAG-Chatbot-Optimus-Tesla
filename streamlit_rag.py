import os
import json
import torch
import asyncio
import streamlit as st
from ollama import AsyncClient
from pinecone import Pinecone
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

# =====================================================================
# PAGE CONFIG
# =====================================================================
st.set_page_config(
    page_title="RAG Chatbot — Optimus Tesla",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# CUSTOM CSS
# =====================================================================
st.markdown("""
<style>
    /* Fond général */
    .stApp { background-color: #0f1117; color: #e8eaf0; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #1a1d2e; }

    /* Titre principal */
    h1 { color: #e8eaf0 !important; }

    /* Badges LLM */
    .badge-blue  { background:#0d1f4a; color:#4f8ef7; padding:6px 14px; border-radius:20px; font-weight:bold; display:inline-block; margin:4px; }
    .badge-green { background:#0a2e1f; color:#3ecf8e; padding:6px 14px; border-radius:20px; font-weight:bold; display:inline-block; margin:4px; }
    .badge-gold  { background:#2e1f00; color:#f5a623; padding:6px 14px; border-radius:20px; font-weight:bold; display:inline-block; margin:4px; }

    /* Bulles de chat */
    .msg-user    { background:#1e2a4a; border-left:3px solid #4f8ef7; padding:12px 16px; border-radius:8px; margin:8px 0; }
    .msg-llama   { background:#112a1e; border-left:3px solid #3ecf8e; padding:12px 16px; border-radius:8px; margin:8px 0; }
    .msg-gemma   { background:#1e1500; border-left:3px solid #f5a623; padding:12px 16px; border-radius:8px; margin:8px 0; }
    .msg-label   { font-size:0.75rem; font-weight:bold; margin-bottom:6px; opacity:0.9; }
    .msg-content { font-size:0.95rem; white-space:pre-wrap; line-height:1.6; }

    /* Input */
    .stTextArea textarea { background:#252840 !important; color:#e8eaf0 !important; border:1px solid #2d3060 !important; border-radius:8px !important; }
    .stButton button { background:#4f8ef7 !important; color:white !important; border:none !important; border-radius:8px !important; font-weight:bold !important; padding:10px 24px !important; }
    .stButton button:hover { background:#3a7de0 !important; }

    /* Separator */
    hr { border-color: #2d3060 !important; }
</style>
""", unsafe_allow_html=True)

# =====================================================================
# CONFIGURATION
# =====================================================================
PINECONE_API_KEY = "pcsk_51qDhW_EPjA2Y71iztTvUwki8ec4E9LM2kp7wnbSYhiuQ7wTj6RKpFCuf99KZ9Fqs13zMu"
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
INDEX_NAME      = "robotrag"
LLM_GENERATEUR  = "llama3:latest"
LLM_CRITIQUE    = "gemma3:12b"

# =====================================================================
# PIPELINE INIT (cached)
# =====================================================================
@st.cache_resource(show_spinner=" Initialisation du pipeline RAG…")
def load_pipeline():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embeddings = HuggingFaceEmbeddings(
        model_name="thenlper/gte-small",
        model_kwargs={"device": device},
    )
    pc = Pinecone(api_key=PINECONE_API_KEY)
    vectorstore = PineconeVectorStore.from_existing_index(
        embedding=embeddings,
        index_name=INDEX_NAME,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    return retriever  # AsyncClient NON mis en cache (lié à l'event loop)

# =====================================================================
# RAG ASYNC PIPELINE
# =====================================================================
async def _rag_async(retriever, client, question):
    docs = await asyncio.to_thread(retriever.invoke, question)
    contexte = "\n".join([d.page_content for d in docs])

    prompt_gen = f"""Tu es un assistant technique expert. 
Utilise les extraits de documents suivants pour répondre à la question.
Si la réponse n'est pas dans le contexte, dis-le clairement.

Contexte :
{contexte}

Question : {question}

Réponse :"""

    resp_llama = await client.chat(
        model=LLM_GENERATEUR,
        messages=[{"role": "user", "content": prompt_gen}]
    )
    reponse_llama = resp_llama["message"]["content"]

    prompt_critique = f"""Tu es un auditeur critique.
Vérifie si la réponse est 100% soutenue par les documents sources.

Documents sources :
{contexte}

Réponse à vérifier :
{reponse_llama}

Instructions :
1. Note 'HALLUCINATION' si une info n'est pas dans les sources.
2. Donne un score de fidélité de 0 à 10.
3. Si score < 8, récris une version corrigée et concise.

Verdict :"""

    resp_gemma = await client.chat(
        model=LLM_CRITIQUE,
        messages=[{"role": "user", "content": prompt_critique}]
    )
    verdict_gemma = resp_gemma["message"]["content"]

    return reponse_llama, verdict_gemma, contexte

def run_rag(question):
    retriever = load_pipeline()
    # Nouveau client à chaque appel pour éviter "Event loop is closed"
    client = AsyncClient()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(_rag_async(retriever, client, question))
    finally:
        loop.close()

# =====================================================================
# SIDEBAR
# =====================================================================
with st.sidebar:
    st.markdown("##  RAG Chatbot")
    st.markdown("**Optimus Tesla — Pipeline 2 étapes**")
    st.markdown("---")

    st.markdown("### 🧩 LLMs utilisés")
    st.markdown(f'<span class="badge-blue">🧠 Génération<br>{LLM_GENERATEUR}</span>', unsafe_allow_html=True)
    st.markdown(f'<span class="badge-gold">🔍 Critique<br>{LLM_CRITIQUE}</span>', unsafe_allow_html=True)
    st.markdown(f'<span class="badge-green">📚 Index<br>Pinecone · {INDEX_NAME}</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ℹ️ Fonctionnement")
    st.markdown("""
1. Ta question est **vectorisée** et les 5 passages les plus pertinents sont récupérés depuis **Pinecone**.
2. **Llama 3** génère une réponse basée sur ce contexte.
3. **Gemma 3:12b** critique la réponse et la corrige si nécessaire.
    """)

    st.markdown("---")
    if st.button("🗑️ Effacer la conversation"):
        st.session_state.messages = []
        st.rerun()

# =====================================================================
# MAIN PAGE
# =====================================================================
st.markdown("#  RAG Chatbot — Optimus Tesla")
st.markdown("Posez vos questions sur le robot **Optimus de Tesla** — réponses basées sur vos documents PDF.")
st.markdown("---")

# État du chat
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# -- Traitement de la question en attente (avant affichage) --
if st.session_state.pending_question:
    question_a_traiter = st.session_state.pending_question
    st.session_state.pending_question = None
    with st.spinner(f"Récupération Pinecone → {LLM_GENERATEUR} → {LLM_CRITIQUE}…"):
        try:
            reponse_llama, verdict_gemma, _ = run_rag(question_a_traiter)
            st.session_state.messages.append({"role": "llama", "content": reponse_llama})
            st.session_state.messages.append({"role": "gemma", "content": verdict_gemma})
        except Exception as e:
            st.error(f"❌ Erreur : {e}")

# -- Affichage historique --
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"""
<div class="msg-user">
  <div class="msg-label" style="color:#4f8ef7;">👤 Vous</div>
  <div class="msg-content">{msg["content"]}</div>
</div>""", unsafe_allow_html=True)

    elif msg["role"] == "llama":
        st.markdown(f"""
<div class="msg-llama">
  <div class="msg-label" style="color:#3ecf8e;">🧠 {LLM_GENERATEUR} — Réponse initiale</div>
  <div class="msg-content">{msg["content"]}</div>
</div>""", unsafe_allow_html=True)

    elif msg["role"] == "gemma":
        st.markdown(f"""
<div class="msg-gemma">
  <div class="msg-label" style="color:#f5a623;">🔍 {LLM_CRITIQUE} — Critique & Verdict</div>
  <div class="msg-content">{msg["content"]}</div>
</div>""", unsafe_allow_html=True)
        st.markdown("---")

# -- Zone de saisie (st.chat_input : fiable pour multi-tour) --
question = st.chat_input("Posez votre question sur le robot Optimus…")
if question and question.strip():
    st.session_state.messages.append({"role": "user", "content": question.strip()})
    st.session_state.pending_question = question.strip()
    st.rerun()
