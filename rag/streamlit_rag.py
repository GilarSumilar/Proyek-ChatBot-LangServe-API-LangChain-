import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader, PyPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from operator import itemgetter

load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

st.set_page_config(page_title="RAG Chatbot - Gilar Sumilar", page_icon=":books:")
st.title("RAG Chatbot (Google Gemini + FAISS)")

if not google_api_key:
    st.error("GOOGLE_API_KEY belum diatur. Tambahkan ke file .env di root proyek.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = google_api_key

EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.8-flash"

@st.cache_resource(show_spinner="Memuat dan mengindeks dokumen...")
def build_vector_store():
    documents = []

    # Load speech.txt
    speech_path = os.path.join("rag", "speech.txt")
    if os.path.exists(speech_path):
        loader = TextLoader(speech_path, encoding="utf-8")
        documents.extend(loader.load())

    # Load PDF
    pdf_path = os.path.join("rag", "CV-Gilar_Sumilar.pdf")
    if os.path.exists(pdf_path):
        loader = PyPDFLoader(pdf_path)
        documents.extend(loader.load())

    # Load web
    try:
        loader = WebBaseLoader(web_paths=("https://example.com",))
        documents.extend(loader.load())
    except Exception:
        pass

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
)

document_prompt = ChatPromptTemplate.from_messages([
    ("system", "Jawab pertanyaan hanya berdasarkan konteks berikut. Jika jawaban tidak ada dalam konteks, katakan tidak ditemukan."),
    ("human", "Konteks:\n{context}\n\nPertanyaan: {input}")
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

document_chain = (
    RunnableLambda(lambda inputs: {**inputs, "context": format_docs(inputs["context"])})
    | document_prompt
    | llm
)

rag_chain = (
    RunnablePassthrough.assign(context=itemgetter("input") | retriever)
    | document_chain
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
        with st.spinner("Mencari jawaban..."):
            try:
                response = rag_chain.invoke({"input": prompt})
                answer = response.content if hasattr(response, "content") else str(response)
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")
