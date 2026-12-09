# streamlit_rag.py — VERSI AGENTIC v2 (LLM dulu, baru cari dokumen)
# Dijalankan dari ROOT proyek: streamlit run rag/streamlit_rag.py
# (path rag/speech.txt dan rag/CV-Gilar_Sumilar.pdf relatif terhadap root.)
#
# Perubahan dari RAG klasik:
# - Dulu: pertanyaan -> retriever (selalu) -> LLM jawab.
# - Sekarang: pertanyaan -> LLM dulu -> LLM putuskan sendiri perlu cari
#   dokumen atau tidak -> kalau perlu, LLM panggil tool search_dokumen
#   dengan kata kunci buatannya sendiri -> hasil tool kembali ke LLM
#   -> LLM jawab (atau cari lagi, maks. 3 langkah).
# - Sapaan dan pertanyaan identitas dijawab langsung tanpa tool.
# - Model chat tetap gemini-3.5-flash-lite, embedding tetap
#   models/gemini-embedding-001, retriever k=2.
# - TIDAK ADA save_local / load_local FAISS di file ini.
#
# PERBAIKAN 2026-12-09: versi sebelumnya memakai
# `from langchain.agents import AgentExecutor, create_tool_calling_agent`,
# dan itu gagal di Python 3.14 dengan error
# `TypeError: 'function' object is not subscriptable` di
# langchain/chains/base.py (pydantic). Versi ini TIDAK mengimpor
# langchain.agents sama sekali. Loop agent-nya ditulis manual dengan
# `llm.bind_tools([search_dokumen])`, hanya memakai langchain_core
# dan langchain_google_genai — sama seperti versi RAG klasik yang
# sebelumnya sudah bisa jalan.
#
# PERBAIKAN 2026-12-09 (thought_signature): versi v2 mengirim balik
# AIMessage berisi functionCall + ToolMessage ke Gemini, dan
# langchain-google-genai 2.1.12 membuang thought_signature saat
# mengubahnya, sehingga Gemini menolak dengan 400. Versi v3 ini tidak
# pernah mengirim balik functionCall; hasil tool ditempel sebagai
# teks biasa di pesan Human berikutnya.

import os
import time
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool

load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

st.set_page_config(page_title="RAG Chatbot - Gilar", page_icon=":books:")
st.title("RAG Chatbot (Google Gemini + FAISS) — Agentic")

if not google_api_key:
    st.error("GOOGLE_API_KEY belum diatur. Tambahkan ke file .env di root proyek.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = google_api_key

EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = (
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
    "Jawablah dalam Bahasa Indonesia, kecuali pengguna memakai bahasa lain."
)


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
llm_with_tools = llm.bind_tools([search_dokumen])


def run_agent(user_question: str):
    """Loop agent manual, maks. 3 langkah tool.

    Mengembalikan (jawaban, daftar_panggilan_tool).
    Tidak memakai langchain.agents, supaya jalan di Python 3.14.

    PERBAIKAN 2026-12-09 (thought_signature): versi sebelumnya mengirim
    balik AIMessage berisi functionCall + ToolMessage ke Gemini, dan
    langchain-google-genai 2.1.12 membuang thought_signature saat
    mengubah pesan itu ke format Gemini, sehingga Gemini menolak dengan
    400 "Function call is missing a thought_signature".
    Versi ini TIDAK PERNAH mengirim balik functionCall / ToolMessage.
    Hasil tool ditempel sebagai teks biasa di pesan Human berikutnya,
    jadi tidak ada functionCall yang perlu di-replay.
    """
    tool_calls_made = []
    search_results = []

    for _step in range(3):
        # Tiap langkah adalah panggilan baru yang bersih: sistem +
        # pertanyaan + hasil pencarian sejauh ini (sebagai teks biasa).
        question_text = user_question
        if search_results:
            question_text += (
                "\n\nHasil pencarian dokumen sejauh ini:\n"
                + "\n\n---\n\n".join(search_results)
                + "\n\nJawablah pertanyaan di atas berdasarkan hasil pencarian itu. "
                "Jika masih kurang, kamu boleh memanggil search_dokumen lagi "
                "dengan kata kunci yang berbeda."
            )

        response = llm_with_tools.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=question_text)]
        )

        if not getattr(response, "tool_calls", None):
            return response.content, tool_calls_made

        # LLM mau cari dokumen: jalankan tool-nya, simpan hasilnya
        # sebagai teks, lalu ulangi loop (panggilan baru, tanpa
        # mengirim balik functionCall-nya).
        for tool_call in response.tool_calls:
            tool_calls_made.append(f"{tool_call['name']}({tool_call['args']})")
            result = search_dokumen.invoke(tool_call["args"])
            search_results.append(str(result))

    # Setelah 3 langkah masih mau cari: jawab dari hasil yang ada.
    final_text = (
        user_question
        + "\n\nHasil pencarian dokumen:\n"
        + "\n\n---\n\n".join(search_results)
        + "\n\nJawablah pertanyaan di atas hanya berdasarkan hasil pencarian itu."
    )
    final = llm.invoke(
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=final_text)]
    )
    return final.content, tool_calls_made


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
                answer, tool_calls_made = run_agent(prompt)
                t_all = time.perf_counter() - t_total

                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})

                if tool_calls_made:
                    st.caption(f"🔧 Tool dipakai: {', '.join(tool_calls_made)}")
                else:
                    st.caption("🔧 Tool tidak dipakai — dijawab langsung oleh LLM.")
                st.caption(f"⏱ Total: {t_all:.2f} dtk")
                print(f"[TIMER] TOTAL pertanyaan (agentic): {t_all:.2f} detik", flush=True)
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")
