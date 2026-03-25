#!/usr/bin/env python
# coding: utf-8

import os
import torch
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import SentenceTransformersTokenTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

# =====================================================================
# 1. CONFIGURATION (Clés API et environnement)
# =====================================================================
# Utilisez votre clé Pinecone actuelle
PINECONE_API_KEY = "pcsk_51qDhW_EPjA2Y71iztTvUwki8ec4E9LM2kp7wnbSYhiuQ7wTj6RKpFCuf99KZ9Fqs13zMu"
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

# =====================================================================
# 2. INITIALISATION DES MODÈLES (Embedding & Splitter)
# =====================================================================
print("⚙️ Initialisation des modèles...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Modèle d'embedding (dimension 384)
embedding_model = HuggingFaceEmbeddings(
    model_name='thenlper/gte-small',
    model_kwargs={'device': device}
)

# Splitter adapté au modèle gte-small (limite à ~512 tokens)
text_splitter = SentenceTransformersTokenTextSplitter(
    model_name='thenlper/gte-small',
    tokens_per_chunk=480,   
    chunk_overlap=50
)

# =====================================================================
# 3. CHARGEMENT ET DÉCOUPAGE DES 3 PDF
# =====================================================================
pdfs_to_process = [
    "optimus-tesla.pdf", 
    "The Rise of Physical AI - From Humanoid Robotics to Industrial Reality-en.pdf",
    "Why Teslas Optimus Robot Matters.pdf"
]

all_chunks = []
print("\n📚 Début du traitement des PDF...")

for pdf_file in pdfs_to_process:
    print(f"  -> Traitement de : {pdf_file}")
    try:
        loader = PyPDFLoader(pdf_file)
        chunks = loader.load_and_split(text_splitter)
        all_chunks.extend(chunks)
        print(f"     ✅ {len(chunks)} morceaux créés.")
    except Exception as e:
        print(f"     ❌ Erreur avec {pdf_file} : {e}")

print(f"\n📊 Total cumulé : {len(all_chunks)} morceaux prêts à être indexés.")

# =====================================================================
# 4. CONFIGURATION DE PINECONE ET INDEXATION
# =====================================================================
print("\n☁️ Connexion à Pinecone...")
pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = 'robotrag'

# Création de l'index s'il n'existe pas déjà
index_names = [index['name'] for index in pc.list_indexes()]
if index_name not in index_names:
    print(f"Création du nouvel index '{index_name}' dans Pinecone...")
    pc.create_index(
        name=index_name,
        dimension=384,  # Requis pour thenlper/gte-small
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        ),
        deletion_protection="disabled"
    )

# Envoi des données vers Pinecone (Upsert)
if all_chunks:
    print("🚀 Envoi des morceaux vers l'index Pinecone en cours...")
    vectorstore = PineconeVectorStore.from_documents(
        documents=all_chunks,
        embedding=embedding_model,
        index_name=index_name
    )
    print("✅ Indexation Pinecone terminée avec succès !")
else:
    print("⚠️ Aucun document à indexer. Vérifiez les noms de vos fichiers PDF.")

# =====================================================================
# 5. TEST RAPIDE DE RECHERCHE (Retrieval)
# =====================================================================
print("\n🔍 Test de recherche dans la base...")
try:
    retriever = vectorstore.as_retriever(search_kwargs={'k': 5})
    query = "What is Physical AI?"
    docs = retriever.invoke(query)
    
    print(f"Question : '{query}'\n")
    for i, doc in enumerate(docs):
        print(f"--- Résultat {i+1} ---")
        print(doc.page_content.replace('\n', ' ')[:300] + "...\n")
except Exception as e:
    print(f"Erreur lors du test : {e}")
