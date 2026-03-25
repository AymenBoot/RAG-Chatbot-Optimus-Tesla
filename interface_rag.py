import os
import json
import torch
import asyncio
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk
from ollama import AsyncClient
from pinecone import Pinecone
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
PINECONE_API_KEY = "pcsk_51qDhW_EPjA2Y71iztTvUwki8ec4E9LM2kp7wnbSYhiuQ7wTj6RKpFCuf99KZ9Fqs13zMu"
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
INDEX_NAME = 'robotrag'
LLM_GENERATEUR = "llama3:latest"
LLM_CRITIQUE    = "gemma3:12b"

# Couleurs
BG_DARK      = "#0f1117"
BG_CARD      = "#1a1d2e"
BG_INPUT     = "#252840"
ACCENT_BLUE  = "#4f8ef7"
ACCENT_GREEN = "#3ecf8e"
ACCENT_GOLD  = "#f5a623"
TEXT_MAIN    = "#e8eaf0"
TEXT_MUTED   = "#8b90a0"
BORDER       = "#2d3060"

# =====================================================================
# 2. INITIALISATION (hors thread principal)
# =====================================================================
_initialized = False
retriever = None
client    = None

def init_pipeline():
    global retriever, client, _initialized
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
    client    = AsyncClient()
    _initialized = True

# =====================================================================
# 3. LOGIQUE RAG
# =====================================================================
async def get_response(model, prompt):
    response = await client.chat(model=model, messages=[{'role': 'user', 'content': prompt}])
    return response['message']['content']

async def rag_pipeline(question):
    docs = await asyncio.to_thread(retriever.invoke, question)
    contexte = "\n".join([d.page_content for d in docs])

    prompt_gen = f"""Tu es un assistant technique expert. Utilise les extraits de documents suivants pour répondre à la question. 
Si la réponse n'est pas dans le contexte, dis-le clairement.

Contexte : {contexte}

Question : {question}

Réponse :"""
    reponse_llama = await get_response(LLM_GENERATEUR, prompt_gen)

    prompt_critique = f"""Tu es un auditeur critique. Vérifie si la réponse est soutenue par les documents sources.

Documents sources : {contexte}

Réponse à vérifier : {reponse_llama}

Instructions :
1. Analyse chaque affirmation. Note 'HALLUCINATION' si non sourcée.
2. Donne un score de fidélité de 0 à 10.
3. Si score < 8, récris une version corrigée et concise.

Verdict :"""
    verdict_gemma = await get_response(LLM_CRITIQUE, prompt_critique)

    return reponse_llama, verdict_gemma, contexte

# =====================================================================
# 4. APPLICATION GUI
# =====================================================================
class RAGApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🤖 RAG Chatbot — Optimus Tesla")
        self.root.geometry("1100x780")
        self.root.configure(bg=BG_DARK)
        self.root.resizable(True, True)

        self._build_header()
        self._build_llm_badges()
        self._build_chat_area()
        self._build_input_area()
        self._build_status_bar()

        # Initialisation du pipeline en arrière-plan
        self._set_status("⚙️  Initialisation du pipeline RAG...", ACCENT_GOLD)
        self._set_input_state("disabled")
        threading.Thread(target=self._do_init, daemon=True).start()

    # ------------------------------------------------------------------
    def _build_header(self):
        frm = tk.Frame(self.root, bg=BG_CARD, pady=14)
        frm.pack(fill="x")

        tk.Label(frm, text="🤖", font=("Segoe UI Emoji", 28), bg=BG_CARD, fg=TEXT_MAIN).pack(side="left", padx=(20, 6))
        title_frm = tk.Frame(frm, bg=BG_CARD)
        title_frm.pack(side="left")
        tk.Label(title_frm, text="RAG Chatbot", font=("Segoe UI", 18, "bold"), bg=BG_CARD, fg=TEXT_MAIN).pack(anchor="w")
        tk.Label(title_frm, text="Optimus Tesla — Pipeline 2 étapes (Génération → Critique)", font=("Segoe UI", 9), bg=BG_CARD, fg=TEXT_MUTED).pack(anchor="w")

        # Indicateur connexion
        self.conn_dot = tk.Label(frm, text="●", font=("Segoe UI", 14), bg=BG_CARD, fg="#e74c3c")
        self.conn_dot.pack(side="right", padx=(0, 10))
        self.conn_label = tk.Label(frm, text="Connexion…", font=("Segoe UI", 9), bg=BG_CARD, fg=TEXT_MUTED)
        self.conn_label.pack(side="right")

    def _build_llm_badges(self):
        frm = tk.Frame(self.root, bg=BG_DARK, pady=8)
        frm.pack(fill="x", padx=20)

        tk.Label(frm, text="LLMs utilisés :", font=("Segoe UI", 9, "bold"), bg=BG_DARK, fg=TEXT_MUTED).pack(side="left", padx=(0, 10))
        self._badge(frm, f"🧠 Génération : {LLM_GENERATEUR}", ACCENT_BLUE)
        self._badge(frm, f"🔍 Critique :    {LLM_CRITIQUE}", ACCENT_GREEN)
        self._badge(frm, "📚 Pinecone : robotrag", ACCENT_GOLD)

    def _badge(self, parent, text, color):
        bg = self._hex_darken(color)
        frm = tk.Frame(parent, bg=bg, padx=10, pady=4)
        frm.pack(side="left", padx=5)
        tk.Label(frm, text=text, font=("Segoe UI", 9, "bold"), bg=bg, fg=color).pack()

    def _hex_darken(self, color):
        """Crée une version très sombre de la couleur pour le fond du badge."""
        r = int(color[1:3], 16)
        g = int(color[3:5], 16)
        b = int(color[5:7], 16)
        return f"#{r//5:02x}{g//5:02x}{b//5:02x}"

    def _build_chat_area(self):
        frm = tk.Frame(self.root, bg=BG_DARK)
        frm.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        self.chat = scrolledtext.ScrolledText(
            frm, wrap=tk.WORD, font=("Consolas", 10),
            bg=BG_CARD, fg=TEXT_MAIN, insertbackground=TEXT_MAIN,
            selectbackground=ACCENT_BLUE, relief="flat",
            borderwidth=0, padx=14, pady=14,
            state="disabled"
        )
        self.chat.pack(fill="both", expand=True)

        # Tags de style
        self.chat.tag_config("user_tag",   foreground=ACCENT_BLUE,  font=("Segoe UI", 9, "bold"))
        self.chat.tag_config("user_msg",   foreground=TEXT_MAIN,    font=("Consolas", 10))
        self.chat.tag_config("llm1_tag",   foreground=ACCENT_BLUE,  font=("Segoe UI", 9, "bold"))
        self.chat.tag_config("llm1_msg",   foreground="#b8d4ff",     font=("Consolas", 10))
        self.chat.tag_config("llm2_tag",   foreground=ACCENT_GREEN,  font=("Segoe UI", 9, "bold"))
        self.chat.tag_config("llm2_msg",   foreground="#a8f0d0",     font=("Consolas", 10))
        self.chat.tag_config("ctx_tag",    foreground=ACCENT_GOLD,   font=("Segoe UI", 9, "bold"))
        self.chat.tag_config("ctx_msg",    foreground="#f5e0a0",     font=("Consolas", 9))
        self.chat.tag_config("separator",  foreground=BORDER,        font=("Consolas", 8))
        self.chat.tag_config("thinking",   foreground=TEXT_MUTED,    font=("Segoe UI", 9, "italic"))

    def _build_input_area(self):
        frm = tk.Frame(self.root, bg=BG_CARD, pady=12, padx=16)
        frm.pack(fill="x", side="bottom")

        self.entry = tk.Text(
            frm, height=3, font=("Segoe UI", 11),
            bg=BG_INPUT, fg=TEXT_MAIN, insertbackground=TEXT_MAIN,
            relief="flat", wrap=tk.WORD, borderwidth=0, padx=10, pady=8
        )
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.entry.bind("<Return>", self._on_enter)
        self.entry.bind("<Shift-Return>", lambda e: None)

        self.send_btn = tk.Button(
            frm, text="Envoyer ▶", font=("Segoe UI", 11, "bold"),
            bg=ACCENT_BLUE, fg="white", activebackground="#3a7de0",
            activeforeground="white", relief="flat", padx=16, pady=8,
            cursor="hand2", command=self._send_question
        )
        self.send_btn.pack(side="right")

    def _build_status_bar(self):
        self.status_var = tk.StringVar(value="")
        self.status_bar = tk.Label(
            self.root, textvariable=self.status_var,
            font=("Segoe UI", 9), bg=BG_DARK, fg=TEXT_MUTED,
            anchor="w", padx=20
        )
        self.status_bar.pack(fill="x", side="bottom")

    # ------------------------------------------------------------------
    def _do_init(self):
        try:
            init_pipeline()
            self.root.after(0, self._on_init_success)
        except Exception as e:
            self.root.after(0, lambda: self._on_init_error(str(e)))

    def _on_init_success(self):
        self._set_status("✅  Pipeline prêt — Posez votre question !", ACCENT_GREEN)
        self._set_input_state("normal")
        self.conn_dot.config(fg=ACCENT_GREEN)
        self.conn_label.config(text="Connecté")
        self._append_chat("🤖 Système", "Bonjour ! Je suis votre assistant RAG spécialisé sur le robot Optimus de Tesla.\n"
                          "Posez-moi n'importe quelle question sur ce sujet.", "llm2_tag", "llm2_msg")

    def _on_init_error(self, err):
        self._set_status(f"❌  Erreur d'initialisation : {err}", "#e74c3c")

    # ------------------------------------------------------------------
    def _on_enter(self, event):
        if not (event.state & 0x1):  # Shift non pressé
            self._send_question()
            return "break"

    def _send_question(self):
        question = self.entry.get("1.0", tk.END).strip()
        if not question or not _initialized:
            return
        self.entry.delete("1.0", tk.END)
        self._set_input_state("disabled")
        self._set_status("🔄  Traitement en cours…", ACCENT_GOLD)

        self._append_chat("👤 Vous", question, "user_tag", "user_msg")
        self._append_raw("\n", "thinking")
        self._append_raw("   ⏳ Récupération du contexte Pinecone… puis génération Llama 3… puis critique Gemma 3…\n\n", "thinking")

        threading.Thread(target=self._run_async_pipeline, args=(question,), daemon=True).start()

    def _run_async_pipeline(self, question):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(rag_pipeline(question))
            self.root.after(0, lambda: self._display_result(*result))
        except Exception as e:
            self.root.after(0, lambda: self._display_error(str(e)))
        finally:
            loop.close()

    def _display_result(self, reponse_llama, verdict_gemma, contexte):
        sep = "─" * 70 + "\n"

        self._append_raw(sep, "separator")
        self._append_chat(f"🧠 {LLM_GENERATEUR}  (Génération)", reponse_llama, "llm1_tag", "llm1_msg")
        self._append_raw("\n" + sep, "separator")
        self._append_chat(f"🔍 {LLM_CRITIQUE}  (Critique & Correction)", verdict_gemma, "llm2_tag", "llm2_msg")
        self._append_raw("\n" + sep + "\n", "separator")

        self._set_status("✅  Réponse générée avec succès.", ACCENT_GREEN)
        self._set_input_state("normal")
        self.entry.focus_set()

    def _display_error(self, err):
        self._append_raw(f"\n❌ Erreur : {err}\n\n", "llm1_tag")
        self._set_status(f"❌ Erreur : {err}", "#e74c3c")
        self._set_input_state("normal")

    # ------------------------------------------------------------------
    def _append_chat(self, label, content, tag_label, tag_content):
        self.chat.config(state="normal")
        self.chat.insert(tk.END, f"\n{label}\n", tag_label)
        self.chat.insert(tk.END, f"{content}\n", tag_content)
        self.chat.config(state="disabled")
        self.chat.see(tk.END)

    def _append_raw(self, text, tag):
        self.chat.config(state="normal")
        self.chat.insert(tk.END, text, tag)
        self.chat.config(state="disabled")
        self.chat.see(tk.END)

    def _set_status(self, msg, color=TEXT_MUTED):
        self.status_var.set(msg)
        self.status_bar.config(fg=color)

    def _set_input_state(self, state):
        self.entry.config(state=state)
        self.send_btn.config(state=state)


# =====================================================================
# 5. LANCEMENT
# =====================================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = RAGApp(root)
    root.mainloop()
