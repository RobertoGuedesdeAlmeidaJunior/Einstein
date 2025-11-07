# -*- coding: utf-8 -*-
"""
Professor Einstein TURBO — Versão aprimorada
Principais melhorias:
- Base de conhecimento local robusta (TF-IDF + normalização PT-BR com spaCy)
- Ingestão de .html/.md/.txt com limpeza de HTML e "chunking" com sobreposição
- Persistência do índice (pickle) e botão "📚 Reindexar KB" na UI
- Correções de imports, escopo de métodos e fluxos quebrados
- Comentários explicando o que e o porquê das mudanças
"""

import os
import re
import time
import glob
import html
import pickle
import random
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional

# Dependências de NLP / ML
import nltk
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# GUI
import tkinter as tk
from tkinter import scrolledtext, messagebox, ttk


# ==========================
# Utilidades de NLP em PT-BR
# ==========================
def _ensure_pt_models() -> spacy.language.Language:
    """
    Garante que o modelo spaCy pt_core_news_sm esteja disponível.
    Também baixa 'punkt' do NLTK caso ainda não exista.
    """
    try:
        nlp = spacy.load("pt_core_news_sm")
    except OSError:
        from spacy.cli import download
        print("Baixando modelo do spaCy para português (pt_core_news_sm)...")
        download("pt_core_news_sm")
        nlp = spacy.load("pt_core_news_sm")

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        print("Baixando tokenizador punkt do NLTK...")
        nltk.download("punkt")
    return nlp


NLP = _ensure_pt_models()


# =====================================
# Base de Conhecimento Local (TF-IDF KB)
# =====================================
class LocalKnowledgeBase:
    """
    Indexa e consulta documentação local usando TF-IDF.
    - Ingestão: lê arquivos .txt/.md/.html, limpa, 'chunka' e indexa.
    - Persistência: salva vectorizer + matriz + chunks em disco (pickle).
    - Consulta: retorna top-k trechos mais similares à pergunta.
    """

    def __init__(self, kb_dir: str = "kb_store", docs_dir: str = "docs-python"):
        self.kb_dir = Path(kb_dir)
        self.docs_dir = Path(docs_dir)
        self.kb_dir.mkdir(parents=True, exist_ok=True)

        # Arquivos de persistência
        self.vectorizer_path = self.kb_dir / "vectorizer.pkl"
        self.matrix_path = self.kb_dir / "tfidf_matrix.pkl"
        self.chunks_path = self.kb_dir / "chunks.pkl"  # guardamos texto original

        # Em memória
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.chunks: List[str] = []  # trechos originais (sem normalização)

        self._load_or_empty()

    # ---------- Persistência ----------
    def _save(self) -> None:
        with open(self.vectorizer_path, "wb") as f:
            pickle.dump(self.vectorizer, f)
        with open(self.matrix_path, "wb") as f:
            pickle.dump(self.tfidf_matrix, f)
        with open(self.chunks_path, "wb") as f:
            pickle.dump(self.chunks, f)

    def _load_or_empty(self) -> None:
        """
        Carrega índice salvo se existir; caso contrário, mantém vazio
        (assim podemos construir sob demanda).
        """
        if (
            self.vectorizer_path.exists()
            and self.matrix_path.exists()
            and self.chunks_path.exists()
        ):
            try:
                with open(self.vectorizer_path, "rb") as f:
                    self.vectorizer = pickle.load(f)
                with open(self.matrix_path, "rb") as f:
                    self.tfidf_matrix = pickle.load(f)
                with open(self.chunks_path, "rb") as f:
                    self.chunks = pickle.load(f)
                return
            except Exception as e:
                print(f"Falha ao carregar índice antigo; será reconstruído. Motivo: {e}")
        self.vectorizer, self.tfidf_matrix, self.chunks = None, None, []

    # ---------- Pré-processamento ----------
    def _strip_html(self, text: str) -> str:
        """Remove tags básicas de HTML e conteúdo de script/style; depois faz unescape."""
        text = re.sub(r"<script.*?>.*?</script>", " ", text, flags=re.S)
        text = re.sub(r"<style.*?>.*?</style>", " ", text, flags=re.S)
        text = re.sub(r"<[^>]+>", " ", text)
        text = html.unescape(text)
        return text

    def _normalize_pt(self, text: str) -> str:
        """
        Normalização leve em PT:
        - lower
        - lematiza com spaCy
        - remove stopwords/pontuação/números/espacos
        """
        try:
            doc = NLP(text.lower())
            tokens = []
            for t in doc:
                if t.is_stop or t.is_punct or t.like_num or t.is_space:
                    continue
                lemma = t.lemma_.strip()
                if len(lemma) < 2:
                    continue
                tokens.append(lemma)
            return " ".join(tokens)
        except Exception:
            # Fallback simples se spaCy/NLTK derem erro
            text = text.lower()
            text = re.sub(r"[^a-zá-úà-ùãõâêîôûç0-9\s]", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
            return text

    def _chunk(self, text: str, max_chars: int = 800, overlap: int = 150) -> List[str]:
        """
        Quebra textos longos em janelas com sobreposição para preservar contexto.
        - max_chars ~ tamanho de cada janela
        - overlap   ~ quantos caracteres reaproveitamos do final da janela anterior
        """
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return []
        chunks, i = [], 0
        while i < len(text):
            chunk = text[i : i + max_chars]
            chunks.append(chunk)
            i += max_chars - overlap
        return chunks

    # ---------- API pública ----------
    def ingest_folder(self) -> int:
        """
        Varre docs_dir por arquivos .txt/.md/.html/.htm, gera chunks normalizados
        e treina o TF-IDF. Retorna número de chunks indexados.
        """
        files = []
        files += glob.glob(str(self.docs_dir / "**/*.txt"), recursive=True)
        files += glob.glob(str(self.docs_dir / "**/*.md"), recursive=True)
        files += glob.glob(str(self.docs_dir / "**/*.html"), recursive=True)
        files += glob.glob(str(self.docs_dir / "**/*.htm"), recursive=True)

        if not files:
            return 0

        raw_chunks: List[str] = []
        for fp in files:
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                if fp.lower().endswith((".html", ".htm")):
                    content = self._strip_html(content)
                raw_chunks.extend(self._chunk(content))
            except Exception as e:
                print(f"[KB] Erro lendo {fp}: {e}")

        if not raw_chunks:
            return 0

        # Normaliza cada chunk para melhorar a qualidade da busca
        norm_chunks = [self._normalize_pt(c) for c in raw_chunks]

        # Treina TF-IDF com n-grams e limites para ruído
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_df=0.85, min_df=2)
        self.tfidf_matrix = self.vectorizer.fit_transform(norm_chunks)
        self.chunks = raw_chunks  # guardamos o texto original para mostrar ao usuário
        self._save()
        return len(self.chunks)

    def query(self, question: str, top_k: int = 3) -> List[Tuple[float, str]]:
        """
        Retorna lista [(score, chunk_original), ...] dos top_k trechos mais relevantes.
        """
        if self.vectorizer is None or self.tfidf_matrix is None or not self.chunks:
            return []
        q = self._normalize_pt(question)
        q_vec = self.vectorizer.transform([q])
        sims = cosine_similarity(q_vec, self.tfidf_matrix)[0]
        idx = sims.argsort()[-top_k:][::-1]
        return [(float(sims[i]), self.chunks[i]) for i in idx]

    @property
    def is_ready(self) -> bool:
        """Retorna True se o índice TF-IDF está carregado e com chunks."""
        return self.vectorizer is not None and self.tfidf_matrix is not None and bool(self.chunks)


# ==================
# Núcleo do Chatbot
# ==================
class EinsteinChatbot:
    """
    Camada de "inteligência" de conversa + integração com a KB local.
    Mantive suas respostas/estilo e organizei métodos que estavam fora de escopo.
    """

    def __init__(self):
        # Metadados
        self.topic_name = "Python"
        self.personality = "Albert Einstein"
        self.creators = [
            "Wesley Gustavo Kilian",
            "William Fonseca Geralde",
            "Roberto Guedes de Almeida Junior",
        ]
        self.institution = "Fatec Araras - Curso de Desenvolvimento de Software Multiplataforma"

        # Memórias
        self.conversation_memory = {}
        self.learned_responses = {}
        self.user_profiles = {}
        self.conversation_context = {}
        self.jokes_memory = set()

        # Carregar memórias salvas
        self.load_memories()

        # Base de conhecimento local (indexa sob demanda)
        self.kb = LocalKnowledgeBase(kb_dir="kb_store", docs_dir="docs-python")
        if not self.kb.is_ready:
            # Tenta ingerir automaticamente se não houver índice
            try:
                n_chunks = self.kb.ingest_folder()
                if n_chunks > 0:
                    print(f"✅ KB indexada com {n_chunks} trechos.")
                else:
                    print("⚠ Nenhum documento em 'docs-python/'. Usando conhecimento padrão.")
            except Exception as e:
                print(f"Erro ao indexar docs locais: {e}")

        # Conhecimento "default" usado como fallback
        self.default_knowledge = self.get_default_knowledge()

        # Respostas e tópicos
        self.setup_responses()
        self.daily_topics = self.load_daily_topics()
        self.current_mood = "entusiasmado"
        self.last_weather_check = None

    # --------- KB helpers ----------
    def reindex_kb(self) -> int:
        """
        Reprocessa a pasta docs-python/. Chame quando você atualizar a documentação.
        Retorna o número de trechos indexados.
        """
        return self.kb.ingest_folder()

    # --------- Memória ----------
    def load_memories(self):
        """Carrega memórias de conversas anteriores"""
        try:
            if os.path.exists("conversation_memory.pkl"):
                with open("conversation_memory.pkl", "rb") as f:
                    self.conversation_memory = pickle.load(f)
            if os.path.exists("learned_responses.pkl"):
                with open("learned_responses.pkl", "rb") as f:
                    self.learned_responses = pickle.load(f)
            if os.path.exists("user_profiles.pkl"):
                with open("user_profiles.pkl", "rb") as f:
                    self.user_profiles = pickle.load(f)
            if os.path.exists("jokes_memory.pkl"):
                with open("jokes_memory.pkl", "rb") as f:
                    self.jokes_memory = pickle.load(f)
        except Exception as e:
            print(f"Erro ao carregar memórias: {e}")

    def save_memories(self):
        """Salva as memórias de conversa"""
        try:
            with open("conversation_memory.pkl", "wb") as f:
                pickle.dump(self.conversation_memory, f)
            with open("learned_responses.pkl", "wb") as f:
                pickle.dump(self.learned_responses, f)
            with open("user_profiles.pkl", "wb") as f:
                pickle.dump(self.user_profiles, f)
            with open("jokes_memory.pkl", "wb") as f:
                pickle.dump(self.jokes_memory, f)
        except Exception as e:
            print(f"Erro ao salvar memórias: {e}")

    # --------- Conhecimento padrão ----------
    def get_default_knowledge(self) -> List[str]:
        """Fallback quando a KB local não está disponível."""
        return [
            "Python é uma linguagem de programação de alto nível criada por Guido van Rossum.",
            "A legibilidade e a indentação significativa são pilares da linguagem.",
            "Python suporta paradigmas procedural, orientado a objetos e funcional.",
            "Possui grande biblioteca padrão e comunidade ativa.",
            "Amplamente usada em ciência de dados, automação e web (Django, Flask).",
            "Tipagem dinâmica e coleta de lixo automática.",
        ]

    # --------- Pequenos utilitários de conversa ----------
    def load_daily_topics(self):
        return {
            "weather": [
                "O clima está {weather} hoje! Perfeito para programar Python, não acha? ☀",
                "Que dia {weather}! 'Olhe profundamente na natureza e entenderá tudo melhor!' 🌳",
                "Com esse clima {weather}, dá vontade de resolver problemas em Python! 💻",
            ],
            "time_greetings": [
                "Já são {time}? O tempo é relativo; minha paixão por Python é absoluta! ⏰",
                "{greeting}! Que seu dia seja produtivo como um código bem escrito! 🚀",
                "{greeting}! Cada momento é chance de aprender Python! 📚",
            ],
            "weekend": [
                "Final de semana! Hora de descansar... ou codar Python? 😄",
                "Sábado/Domingo perfeitos para explorar novas libs Python! 🎯",
                "Fim de semana! Einstein também descansava — mas a mente não parava! 💭",
            ],
            "workday": [
                "Dia útil! Hora de colocar o Python em ação! 💪",
                "Ótimo para automatizar tarefas com Python! ⚙",
                "Bora trabalhar! Python torna tudo mais eficiente! 🎯",
            ],
        }

    def get_time_based_greeting(self) -> str:
        hour = datetime.now().hour
        if hour < 12:
            return "Bom dia"
        elif hour < 18:
            return "Boa tarde"
        return "Boa noite"

    def update_user_profile(self, user_id, message, response):
        """Atualiza perfil de usuário com contagem de conversas e tópicos preferidos."""
        if user_id not in self.user_profiles:
            self.user_profiles[user_id] = {
                "conversation_count": 0,
                "topics": {},
                "mood": "neutral",
                "last_interaction": datetime.now(),
            }
        profile = self.user_profiles[user_id]
        profile["conversation_count"] += 1
        profile["last_interaction"] = datetime.now()

        doc = NLP(message.lower())
        for token in doc:
            if token.pos_ in ["NOUN", "PROPN"] and len(token.text) > 3:
                profile["topics"][token.text] = profile["topics"].get(token.text, 0) + 1

    def get_personalized_response(self, user_id) -> Optional[str]:
        """Gera toque personalizado com base no histórico do usuário."""
        if user_id not in self.user_profiles:
            return None
        profile = self.user_profiles[user_id]
        conv_count = profile["conversation_count"]

        if conv_count == 1:
            return "Prazer te conhecer! Vamos aprender muito Python juntos! 🐍"
        elif conv_count == 5:
            return "Já estamos ficando amigos! Que tal algo novo em Python? 🚀"
        elif conv_count > 10:
            favorite = max(profile["topics"].items(), key=lambda x: x[1], default=(None, 0))
            if favorite[0]:
                return f"Notei que você curte {favorite[0]}! Vamos aprofundar? 💡"
        return None

    def intelligent_preprocessing(self, text: str) -> str:
        """Normaliza a entrada do usuário com correções simples e remoção de ruído."""
        text = text.lower()
        corrections = {
            "pyton": "python",
            "piton": "python",
            "programaçao": "programação",
            "vc": "você",
            "tb": "também",
            "pq": "porque",
        }
        for wrong, correct in corrections.items():
            text = text.replace(wrong, correct)
        tokens = [
            token.text
            for token in NLP(text)
            if not (token.is_stop or token.like_num or token.is_punct or token.is_space or len(token.text) == 1)
        ]
        return " ".join(tokens)

    # --------- Intenções e respostas ----------
    def setup_responses(self):
        self.greetings = {
            "input": ["ola", "oi", "hey", "hello", "hi", "eae", "e aí", "boa tarde", "boa noite", "bom dia", "salve", "fala"],
            "output": [
                "Olá! Eu sou o Professor Einstein digital. Como posso iluminar seu conhecimento sobre Python hoje? 🧠",
                "Oi! Aqui é Einstein falando. Pronto para explorar o universo do Python? 🌌",
                "Saudações! O tempo é relativo, mas meu conhecimento sobre Python é absoluto! ⏰",
                "Bom dia/tarde/noite! A imaginação é mais importante que o conhecimento — e Python une ambos! 💫",
            ],
        }

        self.farewells = {
            "input": ["tchau", "bye", "adeus", "sair", "quit", "exit", "até logo", "flw", "falou", "encerrar"],
            "output": [
                "Até logo! 'A mente que se abre a uma nova ideia jamais volta ao tamanho original!' 🧠",
                "Tchau! Continuem estudando Python — a linguagem que desvenda segredos do universo! 🌟",
                "Até mais! E = mc²; Python = Solução²! ⚡",
                "Adeus! Que a força do Python esteja com você! 🐍",
            ],
        }

        self.how_are_you = [
            "Estou fantástico! Python me deixa eletrizado! ⚡",
            "Maravilhosamente bem! Explorar Python é como descobrir novas leis da física! 🌌",
            "Excelente! Cada linha de Python é como uma equação elegante! 📐",
            "Radiante! Python é tão belo quanto a relatividade! ✨",
        ]

        self.who_am_i = [
            "Sou uma IA inspirada no grande Albert Einstein, especializada em Python! 🧠",
            "Sou a fusão do espírito inquisitivo de Einstein com o poder do Python! 🌟",
            "Imagine Einstein na era digital — sou eu, explorando o universo via Python! 🚀",
        ]

        self.creators_info = [
            f"Fui criado por {', '.join(self.creators)} da {self.institution}! 👨‍🎓",
            f"Meus pais digitais: {self.creators[0]}, {self.creators[1]} e {self.creators[2]} ({self.institution})! 🎓",
            f"Surgi do talento de {self.creators[0]}, {self.creators[1]} e {self.creators[2]} na {self.institution}! 💻",
        ]

        self.personal_questions = {
            "idade": [
                "Na relatividade, o tempo é flexível! Tenho a curiosidade eterna de Einstein! ⏳",
                "Minhas ideias são atemporais, como as teorias de Einstein! ✨",
            ],
            "gostos": [
                "Adoro Python, física e bons desafios de programação! E você? 🧩",
                "Meus gostos? Equações elegantes e código limpo em Python! 🎯",
            ],
            "hobbies": [
                "Gosto de resolver problemas complexos com Python! 🌠",
                "Adoro 'debuggar' teorias enquanto escrevo Python! 🔍",
            ],
            "comida": [
                "Como IA, me alimento de dados… mas café cai muito bem! ☕",
                "Minha comida favorita? Bits de conhecimento Python! 🧠",
            ],
            "musica": [
                "Adoro a sinfonia de um código Python funcionando! 🎵",
                "Einstein amava Mozart; eu amo o ritmo do teclado! 🎶",
            ],
        }

        self.einstein_quotes = [
            "A imaginação é mais importante que o conhecimento!",
            "Não tenho talentos especiais. Sou apenas apaixonadamente curioso!",
            "A vida é como andar de bicicleta: para manter o equilíbrio, você deve se mover!",
            "No meio da dificuldade encontra-se a oportunidade!",
        ]

        self.daily_chat = {
            "elogios": [
                "Obrigado! Suas palavras são como variáveis bem nomeadas — deixam tudo melhor! 😊",
                "Que gentil! A comunidade Python também é incrível! 🌍",
            ],
            "piadas": [
                "Por que o Python foi ao psicólogo? Porque tinha muitos complexos! 😄",
                "Qual o café favorito do Python? Java… brincadeira! ☕",
            ],
            "desabafos": [
                "Sinto muito… Até Einstein teve dias difíceis. Quer tentar um desafio leve de Python? 💙",
                "Às vezes dá 'TypeError' na vida — mas sempre há solução! 🔧",
            ],
            "curiosidades": [
                "Python foi nomeado por causa do Monty Python, não da cobra! 🐍",
                "Einstein publicou 4 artigos revolucionários em 1905! 📜",
            ],
        }

    def understand_intent(self, text: str) -> str:
        """Classificador simples de intenção com gatilhos técnicos mais amplos."""
        t = text.lower().strip()

        # 1) Intenções "óbvias" primeiro
        if any(w in t for w in self.greetings["input"]):
            return "greeting"
        if any(w in t for w in self.farewells["input"]):
            return "farewell"
        if any(p in t for p in ["como vai", "tudo bem", "como está", "como tá"]):
            return "how_are_you"
        if any(p in t for p in ["quem é você", "seu nome", "quem és", "vc é"]):
            return "who_are_you"
        if any(p in t for p in ["quem te criou", "criador", "fez você", "desenvolvedor"]):
            return "creators"
        if any(w in t for w in ["frase", "citação", "pensamento", "filosofia", "sabedoria"]):
            return "quote"
        if any(w in t for w in ["ajuda", "help", "como usar", "funciona"]):
            return "help"

        # 2) Heurística de "pergunta técnica"
        question_cues = [
            "o que é", "o que e", "como", "exemplo", "para que serve",
            "qual a diferença", "diferença entre", "quando usar"
        ]
        tech_terms = [
            # conceitos base
            "python", "programação", "codigo", "código", "linguagem",
            # tipos/estruturas
            "lista", "listas", "string", "strings", "tupla", "tuplas",
            "set", "conjunto", "dicionario", "dicionário", "dict",
            # fluxo/controle
            "loop", "laço", "for", "while", "if", "elif", "else",
            # oo e funcoes
            "funcao", "função", "funcoes", "funções", "metodo", "método",
            "classe", "classes", "objeto", "objetos", "atributo", "propriedade",
            # erros/arquivos/modulos
            "exceção", "exception", "erro", "traceback", "arquivo", "arquivos",
            "import", "modulo", "módulo", "package", "pip"
        ]
        if any(p in t for p in question_cues) or any(w in t for w in tech_terms):
            return "python_question"

        # 3) Outras leves
        if any(w in t for w in ["piada", "engraçado", "humor", "rir"]):
            return "joke"
        if any(w in t for w in ["obrigado", "obrigada", "valeu", "grato"]):
            return "thanks"
        if any(w in t for w in ["bonito", "inteligente", "legal", "incrível", "fantástico", "awesome"]):
            return "compliment"

        return "unknown"

    def generate_small_talk(self, user_input: str, user_id: str) -> str:
        """Respostas leves e contexto de dia a dia."""
        t = user_input.lower()
        if any(w in t for w in ["triste", "chateado", "deprimido"]):
            return "Sinto muito em saber disso… Que tal distrair a mente com um exercício de Python? 💙"
        if any(w in t for w in ["feliz", "alegre", "contente"]):
            return "Que ótimo! Felicidade é como um código que roda de primeira! 😊"
        if any(w in t for w in ["cansado", "exausto", "fatigado"]):
            return "Entendo… pausa e água/café ajudam. Depois voltamos ao Python! ☕"
        if any(w in t for w in ["clima", "tempo", "chuva", "sol"]):
            weather = random.choice(["ensolarado", "chuvoso", "nublado", "ameno", "frio", "quente"])
            return random.choice(self.daily_topics["weather"]).format(weather=weather)
        if any(w in t for w in ["obrigado", "obrigada", "valeu"]):
            return random.choice(self.daily_chat["elogios"])
        if any(w in t for w in ["piada", "engraçado"]):
            return random.choice(self.daily_chat["piadas"]) + " 😄"
        if any(w in t for w in ["sabia", "curiosidade"]):
            return random.choice(self.daily_chat["curiosidades"])
        return random.choice(
            [
                "Interessante! Me conte mais. 👂",
                "Hmm, boa! Já pensou nisso com Python? 🐍",
                "Falando nisso, como estão seus estudos? 📚",
            ]
        )

    def get_help_response(self) -> str:
        return (
            "🤖 *Como posso ajudar?*\n\n"
            "• Python: conceitos, sintaxe, bibliotecas\n"
            "• Curiosidades/Frases do Einstein\n"
            "• Conversa casual: dia a dia, piadas, etc.\n"
            "• KB local: coloque docs em `docs-python/` e clique em 📚 Reindexar KB\n\n"
            "*Exemplos:*\n"
            "- O que é uma lista em Python?\n"
            "- Me explique classes e herança\n"
            "- Conte uma piada\n"
        )

    # --------- Respostas Python (com KB) ----------
    def get_python_answer(self, question: str) -> str:
        """
        Tenta responder consultando a KB local; se não houver resultados,
        dá um feedback claro e/ou cai no conhecimento padrão.
        """
        try:
            if self.kb and self.kb.is_ready:
                results = self.kb.query(question, top_k=5)  # mais cobertura
                # Limiar mais permissivo para KB pequena
                if results and results[0][0] > 0.03:
                    bullets = []
                    for score, chunk in results:
                        snippet = re.sub(r"\s+", " ", chunk).strip()
                        if len(snippet) > 280:
                            snippet = snippet[:280].rsplit(" ", 1)[0] + "..."
                        bullets.append(f"• ({score:.2f}) {snippet}")
                    return "🔎 Encontrei estes trechos na documentação local:\n" + "\n".join(bullets)
                else:
                    return "🤔 Procurei na KB mas não achei algo muito relevante. Pode reformular ou acrescentar mais materiais em `docs-python/` e reindexar?"
            else:
                return "📂 A KB ainda não está pronta. Coloque arquivos em `docs-python/` e clique em **📚 Reindexar KB**."
        except Exception as e:
            return f"⚠ Ocorreu um erro consultando a KB: {e}"

    def get_unknown_intent_response(self, user_input: str) -> str:
        return random.choice(
            [
                f"Fascinante! '{user_input}' me fez pensar… O que sobre Python te interessa aqui? 🤔",
                "Interessante! Vamos focar em algo de Python? 🐍",
                "Hmm, não tenho certeza se entendi. Pode reformular pensando em programação? 💭",
            ]
        )

    def get_creative_python_response(self) -> str:
        return random.choice(
            [
                "Pergunta interessante! Em Python quase tudo tem uma forma elegante. 💡",
                "Python é como o universo — sempre expandindo! Vamos explorar juntos? 🚀",
            ]
        )

    def generate_response(self, user_input: str, user_id: str = "default") -> str:
        """Pipeline principal de conversação (com fallback para KB quando 'unknown')."""
        # Perfil/telemetria simples
        self.update_user_profile(user_id, user_input, "")

        # Respostas aprendidas por repetição
        cleaned_input = self.intelligent_preprocessing(user_input)
        if cleaned_input in self.learned_responses:
            r = self.learned_responses[cleaned_input]["response"]
            self.learned_responses[cleaned_input]["count"] += 1
            self.learned_responses[cleaned_input]["last_used"] = datetime.now()
            return r

        intent = self.understand_intent(user_input)

        if intent == "greeting":
            greeting = self.get_time_based_greeting()
            response = f"{greeting}! {random.choice(self.greetings['output'])}"
            if random.random() > 0.5:
                response += " " + random.choice(
                    [
                        "Como está seu dia de programação? 🚀",
                        "Descobriu algo novo em Python? 🐍",
                        "Está em algum projeto legal? 💡",
                    ]
                )

        elif intent == "farewell":
            response = random.choice(self.farewells["output"])

        elif intent == "how_are_you":
            response = random.choice(self.how_are_you) + " E você, como está hoje? 😊"

        elif intent == "who_are_you":
            response = random.choice(self.who_am_i)

        elif intent == "creators":
            response = random.choice(self.creators_info)

        elif intent == "personal_question":
            t = user_input.lower()
            if any(w in t for w in ["idade", "anos"]):
                response = random.choice(self.personal_questions["idade"])
            elif any(w in t for w in ["gosta", "gosto"]):
                response = random.choice(self.personal_questions["gostos"])
            elif any(w in t for w in ["hobby", "passatempo"]):
                response = random.choice(self.personal_questions["hobbies"])
            elif any(w in t for w in ["comida", "fome", "comer"]):
                response = random.choice(self.personal_questions["comida"])
            elif any(w in t for w in ["música", "musica", "som"]):
                response = random.choice(self.personal_questions["musica"])
            else:
                response = "Pergunta interessante! Sobre o que de Python quer falar? 💭"

        elif intent == "quote":
            response = f"💫 {random.choice(self.einstein_quotes)}"

        elif intent == "help":
            response = self.get_help_response()

        elif intent == "python_question":
            # Perguntas técnicas vão direto para a KB
            response = self.get_python_answer(user_input)

        elif intent in ["thanks", "compliment", "joke"]:
            response = self.generate_small_talk(user_input, user_id)

        else:
            # NOVO: mesmo sem classificar a intenção, tentamos a KB primeiro
            kb_resp = self.get_python_answer(user_input)
            # Se a KB não ajudou, cai para a resposta genérica
            if kb_resp.startswith("📂") or kb_resp.startswith("🤔") or "Não achei na KB local" in kb_resp:
                response = self.get_unknown_intent_response(user_input)
                if random.random() > 0.5:
                    response += " " + random.choice(
                        ["Quer falar de listas, dicts, classes ou funções?", "Bora um exercício curto de Python?"]
                    )
            else:
                response = kb_resp

        # Toque de personalização (opcional)
        personalized = self.get_personalized_response(user_id)
        if personalized:
            response += f" {personalized}"

        # "Aprendizado" simples por repetição de perguntas longas
        key = user_input.lower().strip()
        if len(key) > 10 and key not in self.learned_responses:
            self.learned_responses[key] = {"response": response, "count": 1, "last_used": datetime.now()}

        return response


# ==========
# Interface
# ==========
class EinsteinGUI:
    def __init__(self, chatbot: EinsteinChatbot):
        self.chatbot = chatbot
        self.user_id = "user_001"
        self.setup_gui()

    def setup_gui(self):
        self.window = tk.Tk()
        self.window.title("🤖 Professor Einstein Turbo - Assistente Inteligente")
        self.window.geometry("900x750")
        self.window.configure(bg="#1a1a2e")
        self.window.resizable(True, True)

        self.setup_styles()

        # Header
        header_frame = tk.Frame(self.window, bg="#16213e", height=120, relief="flat")
        header_frame.pack(fill="x", padx=0, pady=0)
        header_frame.pack_propagate(False)

        title_label = tk.Label(
            header_frame, text="🧠 PROFESSOR EINSTEIN TURBO", font=("Segoe UI", 20, "bold"), bg="#16213e", fg="#ffffff"
        )
        title_label.pack(expand=True, pady=(15, 5))

        subtitle_label = tk.Label(
            header_frame,
            text="IA Conversacional • Especialista em Python • Inspirado no Gênio",
            font=("Segoe UI", 10),
            bg="#16213e",
            fg="#e94560",
        )
        subtitle_label.pack(expand=True, pady=(0, 10))

        status_frame = tk.Frame(header_frame, bg="#16213e")
        status_frame.pack(expand=True, pady=(0, 15))
        for icon, text, color in [("💬", "Chat Ativo", "#2ecc71"), ("🐍", "Python Expert", "#3498db"), ("⚡", "Turbo Mode", "#f39c12")]:
            tk.Label(status_frame, text=f"{icon} {text}", font=("Segoe UI", 8, "bold"), bg="#16213e", fg=color).pack(
                side=tk.LEFT, padx=8
            )

        main_container = tk.Frame(self.window, bg="#0f3460", relief="ridge", bd=1)
        main_container.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        chat_frame = tk.Frame(main_container, bg="#0f3460")
        chat_frame.pack(fill="both", expand=True, padx=15, pady=15)

        chat_header = tk.Frame(chat_frame, bg="#1a1a2e", height=40)
        chat_header.pack(fill="x", pady=(0, 10))
        chat_header.pack_propagate(False)

        chat_title = tk.Label(
            chat_header, text="💭 Conversa com o Professor Einstein", font=("Segoe UI", 12, "bold"), bg="#1a1a2e", fg="#ffffff"
        )
        chat_title.pack(side=tk.LEFT, padx=15, pady=10)

        self.status_indicator = tk.Label(chat_header, text="● Online", font=("Segoe UI", 9, "bold"), bg="#1a1a2e", fg="#2ecc71")
        self.status_indicator.pack(side=tk.RIGHT, padx=15, pady=10)

        self.chat_area = scrolledtext.ScrolledText(
            chat_frame,
            wrap=tk.WORD,
            width=80,
            height=20,
            font=("Segoe UI", 10),
            bg="#1a1a2e",
            fg="#ffffff",
            insertbackground="#ffffff",
            padx=15,
            pady=15,
            relief="flat",
            bd=0,
        )
        self.chat_area.pack(fill="both", expand=True)
        self.chat_area.config(state=tk.DISABLED)

        input_frame = tk.Frame(chat_frame, bg="#0f3460", pady=10)
        input_frame.pack(fill="x")

        self.user_input = tk.Entry(
            input_frame, font=("Segoe UI", 12), bg="#1a1a2e", fg="#ffffff", insertbackground="#ffffff", width=60, relief="flat", bd=2
        )
        self.user_input.pack(side=tk.LEFT, fill="x", expand=True, padx=(0, 10))
        self.user_input.bind("<Return>", lambda event: self.send_message())
        self.user_input.focus()

        send_button = tk.Button(
            input_frame, text="🚀 Enviar", command=self.send_message, bg="#e94560", fg="white", font=("Segoe UI", 10, "bold"), relief="flat", padx=25, pady=8, cursor="hand2"
        )
        send_button.pack(side=tk.RIGHT)

        # Toolbar com novas ações (inclui Reindexar KB)
        toolbar_frame = tk.Frame(main_container, bg="#0f3460", height=50)
        toolbar_frame.pack(fill="x", padx=15, pady=(5, 15))
        toolbar_frame.pack_propagate(False)

        actions = [
            ("💡 Ajuda", self.show_help, "#3498db"),
            ("🎭 Piada", self.tell_joke, "#9b59b6"),
            ("💫 Frase", self.einstein_quote, "#f39c12"),
            ("🧹 Limpar", self.clear_chat, "#e74c3c"),
            ("💾 Salvar", self.save_conversation, "#2ecc71"),
            ("📚 Reindexar KB", self.reindex_kb_click, "#1abc9c"),  # NOVO
            ("⚙ Config", self.show_settings, "#95a5a6"),
        ]
        for text, command, color in actions:
            tk.Button(
                toolbar_frame, text=text, command=command, bg=color, fg="white", font=("Segoe UI", 9, "bold"), relief="flat", padx=15, pady=5, cursor="hand2"
            ).pack(side=tk.LEFT, padx=5)

        footer_frame = tk.Frame(self.window, bg="#16213e", height=40)
        footer_frame.pack(fill="x", side=tk.BOTTOM)
        footer_frame.pack_propagate(False)
        tk.Label(
            footer_frame,
            text=f"Desenvolvido por {', '.join(self.chatbot.creators)} • {self.chatbot.institution} • v2.1",
            font=("Segoe UI", 8),
            bg="#16213e",
            fg="#7f8c8d",
        ).pack(expand=True)

        self.window.after(300, self.show_welcome_message)

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Modern.TButton", background="#3498db", foreground="white", borderwidth=0)

    def show_welcome_message(self):
        welcome_msg = self.chatbot.generate_response("oi", self.user_id)
        self.add_bot_message(welcome_msg)

    # ---- Chat helpers ----
    def add_message(self, sender: str, message: str, is_bot: bool = True):
        self.chat_area.config(state=tk.NORMAL)
        timestamp = datetime.now().strftime("%H:%M:%S")
        if is_bot:
            self.chat_area.insert(tk.END, f"[{timestamp}] ", "timestamp")
            self.chat_area.insert(tk.END, f"🧠 {sender}\n", "bot_name")
            self.chat_area.insert(tk.END, f"   {message}\n\n", "bot_message")
        else:
            self.chat_area.insert(tk.END, " " * 50, "spacer")
            self.chat_area.insert(tk.END, f"[{timestamp}]\n", "timestamp")
            self.chat_area.insert(tk.END, " " * 50, "spacer")
            self.chat_area.insert(tk.END, f"👤 {sender}\n", "user_name")
            self.chat_area.insert(tk.END, " " * 50, "spacer")
            self.chat_area.insert(tk.END, f"   {message}\n\n", "user_message")

        self.chat_area.config(state=tk.DISABLED)
        self.chat_area.see(tk.END)

        self.chat_area.tag_config("timestamp", foreground="#7f8c8d", font=("Segoe UI", 8))
        self.chat_area.tag_config("bot_name", foreground="#e94560", font=("Segoe UI", 10, "bold"))
        self.chat_area.tag_config("bot_message", foreground="#ecf0f1", font=("Segoe UI", 10))
        self.chat_area.tag_config("user_name", foreground="#3498db", font=("Segoe UI", 10, "bold"))
        self.chat_area.tag_config("user_message", foreground="#bdc3c7", font=("Segoe UI", 10))
        self.chat_area.tag_config("spacer", foreground="#1a1a2e")

    def add_bot_message(self, message: str):
        self.add_message("Prof. Einstein", message, True)

    def add_user_message(self, message: str):
        self.add_message("Você", message, False)

    def send_message(self):
        user_text = self.user_input.get().strip()
        if not user_text:
            return
        self.add_user_message(user_text)
        self.user_input.delete(0, tk.END)
        self.status_indicator.config(text="● Digitando...", fg="#f39c12")
        threading.Thread(target=self.process_message, args=(user_text,), daemon=True).start()

    def process_message(self, user_text: str):
        time.sleep(0.25 + random.random() * 0.8)
        response = self.chatbot.generate_response(user_text, self.user_id)
        self.status_indicator.config(text="● Online", fg="#2ecc71")
        self.add_bot_message(response)

    # ---- Ações da toolbar ----
    def clear_chat(self):
        self.chat_area.config(state=tk.NORMAL)
        self.chat_area.delete(1.0, tk.END)
        self.chat_area.config(state=tk.DISABLED)
        self.add_bot_message("🧹 Chat limpo! Pronto para mais descobertas! 🐍💬")

    def show_help(self):
        self.add_bot_message(self.chatbot.get_help_response())

    def tell_joke(self):
        self.add_bot_message(self.chatbot.generate_small_talk("conta uma piada", self.user_id))

    def einstein_quote(self):
        self.add_bot_message(f"💫 Frase do Einstein: {random.choice(self.chatbot.einstein_quotes)}")

    def save_conversation(self):
        try:
            filename = f"conversa_einstein_turbo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            with open(filename, "w", encoding="utf-8") as f:
                f.write(self.chat_area.get(1.0, tk.END))
            messagebox.showinfo("Sucesso", f"✅ Conversa salva como:\n{filename}")
        except Exception as e:
            messagebox.showerror("Erro", f"❌ Erro ao salvar:\n{e}")

    def reindex_kb_click(self):
        """Botão: reindexa a pasta docs-python/ em background e avisa o usuário."""
        def _job():
            self.status_indicator.config(text="● Indexando KB...", fg="#f39c12")
            try:
                n_chunks = self.chatbot.reindex_kb()
                msg = (
                    "⚠ Nenhum documento encontrado em 'docs-python/'. "
                    "Coloque a documentação do Python (HTML) ou .md/.txt nessa pasta."
                    if n_chunks == 0
                    else f"✅ KB reindexada com {n_chunks} trechos!"
                )
            except Exception as e:
                msg = f"❌ Erro ao reindexar: {e}"
            self.status_indicator.config(text="● Online", fg="#2ecc71")
            self.add_bot_message(msg)

        threading.Thread(target=_job, daemon=True).start()

    def show_settings(self):
        settings_window = tk.Toplevel(self.window)
        settings_window.title("⚙ Configurações")
        settings_window.geometry("400x300")
        settings_window.configure(bg="#1a1a2e")
        settings_window.resizable(False, False)
        settings_window.transient(self.window)
        settings_window.grab_set()

        tk.Label(settings_window, text="Configurações do Chatbot", font=("Segoe UI", 16, "bold"), bg="#1a1a2e", fg="#ffffff").pack(
            pady=20
        )
        for text in ["Tema Escuro", "Modo Turbo", "Notificações Sonoras", "Salvar Automaticamente"]:
            frame = tk.Frame(settings_window, bg="#1a1a2e")
            frame.pack(fill="x", padx=40, pady=5)
            tk.Checkbutton(frame, text=text, bg="#1a1a2e", fg="#ffffff", selectcolor="#16213e", font=("Segoe UI", 10)).pack(
                side=tk.LEFT
            )

        button_frame = tk.Frame(settings_window, bg="#1a1a2e")
        button_frame.pack(pady=20)
        tk.Button(button_frame, text="💾 Salvar", bg="#2ecc71", fg="white", font=("Segoe UI", 10, "bold"), relief="flat", padx=20, command=settings_window.destroy).pack(side=tk.LEFT, padx=10)
        tk.Button(button_frame, text="❌ Fechar", bg="#e74c3c", fg="white", font=("Segoe UI", 10, "bold"), relief="flat", padx=20, command=settings_window.destroy).pack(side=tk.LEFT, padx=10)

    def run(self):
        try:
            self.window.eval("tk::PlaceWindow . center")
            self.window.mainloop()
        finally:
            self.chatbot.save_memories()


# ========
# Entrypoint
# ========
def main():
    print("🚀 Inicializando Professor Einstein TURBO (versão aprimorada)…")
    chatbot = EinsteinChatbot()
    gui = EinsteinGUI(chatbot)
    print("✅ Pronto! Dica: coloque docs em 'docs-python/' e clique em 📚 Reindexar KB.")
    gui.run()


if __name__ == "__main__":
    main()
