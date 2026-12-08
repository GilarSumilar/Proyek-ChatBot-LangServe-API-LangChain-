# streamlit_rag_fast.py — VERSI CEPAT untuk rag/streamlit_rag.py
# Dijalankan dari ROOT proyek: streamlit run rag/streamlit_rag.py
# (file ini menggantikan rag/streamlit_rag.py; path rag/speech.txt dan
#  rag/CV-Gilar_Sumilar.pdf di bawah ini relatif terhadap root proyek.)
# Perubahan dari rag/streamlit_rag.py yang asli:
# 1. Model chat diganti ke gemini-3.5-flash-lite (terbukti jalan di tes 2026-12-08,
#    sedangkan gemini-3.8-flash saat itu 503 karena kelebihan permintaan).
# 2. WebBaseLoader example.com dihapus (tidak relevan, hanya menahan startup).
# 3. Jawaban di-streaming, jadi muncul kata per kata, tidak menunggu selesai.
# 4. Timer sederhana tetap ada, supaya terlihat bedanya.
# 5. Prompt diperbaiki 2026-12-08: sapaan dan pertanyaan identitas tidak lagi
#    dijawab "Tidak ditemukan.", dan "Tidak ditemukan dalam dokumen." hanya
#    untuk pertanyaan faktual yang memang tidak ada di konteks.
# TIDAK ADA save_local / load_local FAISS di file ini.
#
# CARA PAKAI:
# 1. Simpan file ini sebagai rag/streamlit_rag.py (menggantikan file lama).
# 2. Pastikan .env dengan GOOGLE_API_KEY ada di root.
# 3. Jalankan dari root: streamlit run rag/streamlit_rag.py

import os
import time
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

st.set_page_config(page_title="RAG Chatbot - Gilar Sumilar", page_icon=":books:")
st.title("RAG Chatbot (Google Gemini + FAISS)")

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

llm = ChatGoogleGenerativeAI(
    model=CHAT_MODEL,
    google_api_key=google_api_key,
    streaming=True,
)

document_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Kamu adalah chatbot RAG Gilar Sumilar, asisten AI yang menjawab "
        "berdasarkan dokumen yang tersedia (speech.txt dan CV Gilar Sumilar). "
        "Kamu bukan Gilar Sumilar, jangan mengaku sebagai dia.\n\n"
        "Aturan menjawab:\n"
        "1. Sapaan atau basa-basi (misalnya halo, hai, selamat pagi, apa kabar): "
        "jawab dengan ramah, perkenalkan dirimu singkat sebagai chatbot RAG "
        "Gilar Sumilar, dan tawarkan bantuan. Jangan jawab 'Tidak ditemukan.'\n"
        "2. Pertanyaan tentang identitasmu (misalnya siapa kamu, siapa yang menjawab): "
        "jawab bahwa kamu adalah chatbot RAG Gilar Sumilar, bukan Gilar sendiri.\n"
        "3. Pertanyaan faktual tentang isi dokumen: jawab hanya berdasarkan konteks "
        "berikut. Jangan mengarang atau menambahkan fakta dari luar konteks.\n"
        "4. Jika jawaban faktual tidak ada dalam konteks, katakan: "
        "'Tidak ditemukan dalam dokumen.' Lalu sebutkan secara singkat topik apa "
        "saja yang bisa kamu jawab dari dokumen tersebut.\n"
        "Jawablah dalam Bahasa Indonesia, kecuali pengguna memakai bahasa lain.",
    ),
    ("human", "Konteks:\n{context}\n\nPertanyaan: {input}")
])


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


document_chain = (
    RunnableLambda(lambda inputs: {**inputs, "context": format_docs(inputs["context"])})
    | document_prompt
    | llm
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
        try:
            t_total = time.perf_counter()

            t0 = time.perf_counter()
            docs = retriever.invoke(prompt)
            t_retriever = time.perf_counter() - t0
            print(f"[TIMER] retriever: {t_retriever:.2f} detik", flush=True)

            # Streaming: jawaban langsung tampil kata per kata.
            # st.write_stream mengembalikan teks lengkap setelah selesai.
            answer = st.write_stream(
                document_chain.stream({"input": prompt, "context": docs})
            )

            t_all = time.perf_counter() - t_total
            print(f"[TIMER] TOTAL pertanyaan: {t_all:.2f} detik", flush=True)
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.caption(
                f"⏱ Retriever: {t_retriever:.2f} dtk | Total: {t_all:.2f} dtk"
            )
        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")
