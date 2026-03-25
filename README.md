# 🤖 RAG Chatbot — Optimus Tesla

A **Retrieval-Augmented Generation (RAG)** chatbot specialized in Tesla's Optimus humanoid robot, built with a 2-step LLM pipeline (Generation + Critique) and a Streamlit web interface.

---

## 🏗️ Architecture

```
PDF Documents
     │
     ▼
[Chunking — thenlper/gte-small] → [Embeddings 384D]
                                         │
                                   [Pinecone DB]
                                   index: robotrag
                                         │
                              User Question (vectorized)
                                         │
                                 [Retriever Top-K=5]
                                         │
                    ┌────────────────────┘
                    ▼
             [Llama 3:latest]   ← Step 1: GENERATION
                    │
                    ▼
             [Gemma 3:12b]      ← Step 2: CRITIQUE & CORRECTION
                    │
                    ▼
             Final Answer
```

---

## 📁 Project Structure

| File | Role |
|---|---|
| `rag_ESTTV2 .py` | Indexes PDF documents into Pinecone |
| `boucle_rag .py` | Evaluation loop — scores the pipeline (1→5) |
| `streamlit_rag.py` | **Main app** — Streamlit chat interface |
| `qa_optimus.json` | Q&A reference dataset (30 questions, 3 docs) |

---

## ⚙️ Tech Stack

| Component | Technology |
|---|---|
| Embedding Model | `thenlper/gte-small` (HuggingFace, 384D) |
| Vector Database | Pinecone Serverless (`robotrag`, cosine) |
| LLM — Generation | `llama3:latest` via Ollama (local) |
| LLM — Critique | `gemma3:12b` via Ollama (local) |
| Interface | Streamlit |
| Chunking | `SentenceTransformersTokenTextSplitter` (480 tokens, overlap 50) |

---

## 🚀 Getting Started

### 1. Prerequisites
- [Ollama](https://ollama.com/) installed and running locally
- A [Pinecone](https://www.pinecone.io/) account and API key

### 2. Pull the LLM models
```bash
ollama pull llama3:latest
ollama pull gemma3:12b
```

### 3. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 4. Index your PDF documents
```bash
python "rag_ESTTV2 .py"
```

### 5. Launch the chatbot
```bash
streamlit run streamlit_rag.py
```

Open your browser at **http://localhost:8501**

---

## 🔑 Configuration

Edit the following constants at the top of each script:

```python
PINECONE_API_KEY = "your-api-key-here"
INDEX_NAME       = "robotrag"
LLM_GENERATEUR   = "llama3:latest"
LLM_CRITIQUE     = "gemma3:12b"
```

---

## 📊 Evaluation

Run the evaluation loop to benchmark the pipeline on the 30-question dataset:
```bash
python "boucle_rag .py"
```
Results are saved in `resultats_rag_optimus.json`.

**Achieved score: ~4.5 / 5** ✅

---

## 📚 Source Documents

Three PDF documents on Tesla's Optimus robot:
1. Technical specifications of Optimus
2. *The Rise of Physical AI* — Humanoid robotics architecture
3. *Why Tesla's Optimus Robot Matters* — Strategic context

---

## 🔒 Note

This project runs **100% locally** via Ollama — no data is sent to external LLM providers.
