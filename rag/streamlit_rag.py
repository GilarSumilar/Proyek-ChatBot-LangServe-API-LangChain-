# streamlit_rag.py — VERSI AGENTIC (LLM dulu, baru cari dokumen)
# Dijalankan dari ROOT proyek: streamlit run rag/streamlit_rag.py
# (path rag/speech.txt dan rag/CV-Gilar_Sumilar.pdf relatif terhadap root.)
#
# Perubahan dari RAG klasik:
# - Dulu: pertanyaan -> retriever (selalu) -> LLM jawab.
# - Sekarang: pertanyaan -> LLM (agent) dulu -> LLM putuskan sendiri
#   perlu cari dokumen atau tidak -> kalau perlu, LLM panggil tool
#   search_dokumen dengan kata kunci buatannya sendiri -> hasil tool
#   kembali ke LLM -> LLM jawab (atau cari lagi, maks. 3 langkah).
# - Sapaan dan pertanyaan identitas dijawab langsung tanpa tool.
# - Model chat tetap gemini-3.5-flash-lite, embedding tetap
#   models/gemini-embedding-001, retriever k=2.
# - TIDAK ADA save_local / load_local FAISS di file ini.
# - Karena agent butuh beberapa giliran LLM, jawaban tidak lagi
#   di-streaming kata per kata; sebagai gantinya ditampilkan langkah
#   tool yang dipakai di bawah jawaban.

import os
import time
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent

load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

st.set_page_config(page_title="RAG Chatbot - Gilar Sumilar", page_icon=":books:")
st.title("RAG Chatbot (Google Gemini + FAISS) — Agentic")

if not google_api_key:
    st.error("GOOGLE_API_KEY belum diatur. Tambahkan ke file .env di root proyek.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = google_api_key

EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"


@st.cache_resource(show_spinner="Memuat dan mengindeks dokumen...")
def build_vector_store():
    documents = []

    speech_path = os.path.join("rag", "speech.txt")
    if os.path.exists(speech_path):
        loader = TextLoader(speech_path, encoding="utf-8")
        documents.extend(loader.load())

    pdf_path = os.path.join("rag", "CV-Gilar_Sumilar.pdf")
    if os.path.exists(pdf_path):
        loader = PyPDFLoader(pdf_path)
        documents.extend(loader.load())

    if not documents:
        raise RuntimeError("Tidak ada dokumen yang berhasil dimuat.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=google_api_key,
    )

    db = FAISS.from_documents(documents=chunks, embedding=embeddings)
    return db


try:
    db = build_vector_store()
except Exception as e:
    st.error(f"Gagal membangun vector store: {e}")
    st.stop()

retriever = db.as_retriever(search_kwargs={"k": 2})


@tool
def search_dokumen(query: str) -> str:
    """Cari potongan dokumen yang relevan dengan pertanyaan.

    Gunakan tool ini HANYA untuk pertanyaan faktual yang jawabannya
    mungkin ada di dokumen (speech.txt dan CV Gilar Sumilar), misalnya
    tentang pengalaman kerja, pendidikan, atau isi pidato.
    Jangan gunakan untuk sapaan atau pertanyaan tentang identitas chatbot.
    """
    docs = retriever.invoke(query)
    if not docs:
        return "Tidak ada dokumen yang relevan ditemukan."
    return "\n\n".join(doc.page_content for doc in docs)


llm = ChatGoogleGenerativeAI(
    model=CHAT_MODEL,
    google_api_key=google_api_key,
)

agent_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Kamu adalah chatbot RAG Gilar Sumilar, asisten AI yang menjawab "
        "berdasarkan dokumen yang tersedia (speech.txt dan CV Gilar Sumilar). "
        "Kamu bukan Gilar Sumilar, jangan mengaku sebagai dia.\n\n"
        "Kamu punya satu tool: search_dokumen.\n"
        "1. Sapaan atau basa-basi (misalnya halo, hai, selamat pagi): "
        "jawab langsung dengan ramah, tanpa memanggil tool.\n"
        "2. Pertanyaan tentang identitasmu (misalnya siapa kamu, siapa yang menjawab): "
        "jawab langsung bahwa kamu adalah chatbot RAG Gilar Sumilar, "
        "bukan Gilar sendiri, tanpa memanggil tool.\n"
        "3. Pertanyaan faktual tentang isi dokumen: panggil search_dokumen "
        "dengan kata kunci yang kamu buat dari pertanyaan pengguna, lalu "
        "jawab hanya berdasarkan hasil tool itu. Jangan mengarang.\n"
        "4. Jika hasil tool tidak relevan atau tidak ada jawabannya, katakan: "
        "'Tidak ditemukan dalam dokumen.'\n"
        "Jawablah dalam Bahasa Indonesia, kecuali pengguna memakai bahasa lain.",
    ),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, [search_dokumen], agent_prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_dokumen],
    verbose=True,
    max_iterations=3,
    handle_parsing_errors=True,
    return_intermediate_steps=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ketik pertanyaan Anda..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Berpikir... (LLM memutuskan dulu, baru cari dokumen bila perlu)"):
            try:
                t_total = time.perf_counter()
                response = agent_executor.invoke({"input": prompt})
                t_all = time.perf_counter() - t_total

                answer = response.get("output", "")
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})

                steps = response.get("intermediate_steps", [])
                if steps:
                    calls = []
                    for action, _observation in steps:
                        calls.append(f"{action.tool}({action.tool_input})")
                    st.caption(f"🔧 Tool dipakai: {', '.join(calls)}")
                else:
                    st.caption("🔧 Tool tidak dipakai — dijawab langsung oleh LLM.")
                st.caption(f"⏱ Total: {t_all:.2f} dtk")
                print(f"[TIMER] TOTAL pertanyaan (agentic): {t_all:.2f} detik", flush=True)
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")
