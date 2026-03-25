import os
import json
import torch
import asyncio
import numpy as np
from ollama import AsyncClient
from pinecone import Pinecone
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
FICHIER_REFERENCE = "qa_optimus.json" 
FICHIER_RESULTATS = "resultats_rag_optimus.json"
MODELES = ["gemma3:12b", "llama3:latest"]
MODELE_ARBITRE = "gemma3:12b"

# API Pinecone
PINECONE_API_KEY = "pcsk_51qDhW_EPjA2Y71iztTvUwki8ec4E9LM2kp7wnbSYhiuQ7wTj6RKpFCuf99KZ9Fqs13zMu"
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
INDEX_NAME = 'robotrag'

# =====================================================================
# 2. INITIALISATION
# =====================================================================
print("⚙️ Initialisation des modèles...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'

embedding_model = HuggingFaceEmbeddings(
    model_name='thenlper/gte-small',
    model_kwargs={'device': device}
)

pc = Pinecone(api_key=PINECONE_API_KEY)
vectorstore = PineconeVectorStore.from_existing_index(
    embedding=embedding_model,
    index_name=INDEX_NAME
)
retriever = vectorstore.as_retriever(search_kwargs={'k': 5})

client = AsyncClient()

# =====================================================================
# 3. LOGIQUE RAG : 2 ÉTAPES (GÉNÉRATION & CRITIQUE)
# =====================================================================
async def get_response(model, prompt):
    response = await client.chat(model=model, messages=[{'role': 'user', 'content': prompt}])
    return response['message']['content']

async def process_question(item):
    question = item['question']
    reponse_exacte = item['reponse_reference']
    
    print(f"🔄 Traitement Question {item['id']}: {question}")
    
    # --- A. Récupération du contexte (Pinecone) ---
    docs = await asyncio.to_thread(retriever.invoke, question)
    contexte = "\n".join([d.page_content for d in docs])
    
    # --- Étape 1 : Le Prompt de Génération (pour Llama 3) ---
    prompt_generation = f"""
    Tu es un assistant technique. Utilise les extraits de documents suivants pour répondre à la question de l'utilisateur. Si la réponse n'est pas dans le contexte, dis explicitement que tu ne sais pas. Ne cherche pas à inventer.

    Contexte : {contexte}

    Question : {question}

    Réponse :
    """
    reponse_llama = await get_response("llama3:latest", prompt_generation)
    
    # --- Étape 2 : Le Prompt de Critique (pour Gemma 3:12b) ---
    prompt_critique = f"""
    Tu es un auditeur de données critique. Ton rôle est de vérifier si la réponse fournie par un autre IA est 100% soutenue par les documents sources.

    Documents sources : {contexte}

    Réponse à vérifier : {reponse_llama}

    Instructions :
    1. Analyse chaque affirmation de la réponse.
    2. Si une information n'est pas présente dans les sources, note-la comme 'HALLUCINATION'.
    3. Donne un score de fidélité de 0 à 10.
    4. Si le score est inférieur à 8, récris une version corrigée et plus concise.

    Verdict :
    """
    verdict_gemma = await get_response("gemma3:12b", prompt_critique)
    
    # --- Évaluation Finale (Score de 1 à 5) ---
    prompt_eval = f"""
    Compare la "Réponse Finale" avec la "Réponse de Référence". Modèle de notation de 1 à 5.
    5 = Parfait, 1 = Faux.
    
    Réponse de Référence: {reponse_exacte}
    Réponse Finale (Verdict): {verdict_gemma}
    
    Renvoie UNIQUEMENT un chiffre entre 1 et 5.
    """
    score_raw = await get_response("gemma3:12b", prompt_eval)
    
    try:
        score_str = ''.join(filter(str.isdigit, score_raw))
        score = int(score_str[0]) if score_str else 0
    except:
        score = 0
        
    print(f"✅ Question {item['id']} terminée (Score: {score}/5)")
    
    return {
        "id": item['id'],
        "question": question,
        "reponse_reference": reponse_exacte,
        "reponse_initiale_llama": reponse_llama,
        "verdict_gemma": verdict_gemma,
        "score": score
    }

async def main():
    try:
        with open(FICHIER_REFERENCE, 'r', encoding='utf-8') as f:
            raw = json.load(f)
    except Exception as e:
        print(f"❌ Erreur lors du chargement de {FICHIER_REFERENCE} : {e}")
        return

    # Supporte les deux formats :
    # 1. Format plat  : [{"id":1, "question":..., "reponse_reference":...}, ...]
    # 2. Format imbriqué : [{"document":..., "qa_pairs":[{"question":..., "answer":...}]}, ...]
    data_ref = []
    counter  = 1
    if raw and isinstance(raw[0], dict) and "qa_pairs" in raw[0]:
        for doc in raw:
            for pair in doc.get("qa_pairs", []):
                data_ref.append({
                    "id": counter,
                    "question": pair["question"],
                    "reponse_reference": pair.get("answer", pair.get("reponse_reference", "")),
                    "document": doc.get("document", "")
                })
                counter += 1
    else:
        data_ref = raw  # Format plat original

    print(f"\n🚀 Lancement Workflow 2 ÉTAPES (Llama 3 -> Gemma 3) sur {len(data_ref)} questions...\n")
    
    # Limiter la concurrence
    semaphore = asyncio.Semaphore(2)

    async def sem_process(item):
        async with semaphore:
            return await process_question(item)

    results = await asyncio.gather(*(sem_process(item) for item in data_ref))
    
    scores = [r['score'] for r in results]
    moyenne = np.mean(scores) if scores else 0
    
    print(f"\n🏁 Terminé ! Moyenne générale : {moyenne:.2f}/5")
    
    results.append({"moyenne_generale": moyenne})
    
    with open(FICHIER_RESULTATS, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    
    print(f"📁 Résultats sauvegardés dans '{FICHIER_RESULTATS}'.")

if __name__ == "__main__":
    asyncio.run(main())
