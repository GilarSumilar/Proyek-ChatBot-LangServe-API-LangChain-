SISTEM: Proyek ChatBot, LangServe API & RAG (LangChain)

DESCRIPSI
Proyek ini berisi implementasi chatbot berbasis LangChain menggunakan model lokal (Ollama Llama 3.2) dan cloud (Google Gemini), backend API menggunakan FastAPI & LangServe, antarmuka Streamlit, serta contoh Retrieval-Augmented Generation (RAG) dengan PDF dan FAISS.

STRUKTUR DIREKTORI
Buat ChatBot/
├── api/
│   ├── app.py          # FastAPI backend server dengan rute LangServe (/gemini & /ollama)
│   ├── client.py       # Streamlit client untuk berinteraksi dengan LangServe API
│   └── cline.py        # Salinan client streamlit
├── chatbot/
│   ├── app.py          # Antarmuka chatbot Streamlit langsung dengan Google Gemini
│   ├── localama.py     # Antarmuka chatbot Streamlit langsung dengan Ollama (Llama 3.2)
│   └── requirements.txt
├── rag/
│   ├── simplerag.ipynb  # Contoh load, split, embedding, dan pencarian dokumen
│   ├── CV-Gilar_Sumilar.pdf
│   └── speech.txt
├── agents/
│   └── agents.ipynb     # Assistant dengan routing Wikipedia, Arxiv, dan LangSmith
├── .env                # File konfigurasi API Key (Google, LangChain)
├── requirements.txt    # Daftar dependensi lengkap proyek
└── README.md           # Petunjuk penggunaan proyek

PRASYARAT SISTEM
1. Python 3.10+
2. Ollama (terinstal dan berjalan), model llama3.2
3. Google Gemini API Key (dari Google AI Studio)
4. LangChain API Key (opsional, untuk LangSmith)

INSTALASI
1. py -m pip install -r requirements.txt
2. Buat file .env di root proyek:
   GOOGLE_API_KEY=your_google_api_key_here
   LANGCHAIN_API_KEY=your_langchain_api_key_here

CARA MENJALANKAN APLIKASI

Opsi 1: Chatbot Lokal Ollama (Streamlit Langsung)
py -m streamlit run chatbot\localama.py
Buka http://localhost:8501

Opsi 2: Chatbot Google Gemini (Streamlit Langsung)
py -m streamlit run chatbot\app.py
Buka http://localhost:8501

Opsi 3: Menjalankan API Server LangServe (FastAPI Backend)
py api\app.py
Server di http://localhost:8000
Swagger UI: http://localhost:8000/docs
LangServe Playground Ollama: http://localhost:8000/ollama/playground/
LangServe Playground Gemini: http://localhost:8000/gemini/playground/

Opsi 4: Menjalankan Client Streamlit untuk LangServe
py -m streamlit run api\client.py

RUTE API LANG SERVE
- /gemini : Pembuatan essay menggunakan Google Gemini (model: gemini-3.5-flash-lite)
- /ollama : Pembuatan puisi menggunakan Ollama Llama 3.2 (model: llama3.2:latest)

MENJALANKAN CONTOH RAG
Notebook rag/simplerag.ipynb mendemonstrasikan:
- Memuat teks dari speech.txt
- Memuat dokumen PDF menggunakan PyPDFLoader
- Memuat konten web menggunakan WebBaseLoader
- Memecah dokumen menjadi chunk (1000 karakter, overlap 200)
- Membuat embedding menggunakan Google Gemini (models/gemini-embedding-001)
- Menyimpan dan mencari dokumen dengan FAISS
- Mengambil konteks melalui Retriever, memprosesnya dengan Document Chain, dan menghasilkan jawaban melalui model chat Gemini (gemini-3.8-flash)

Jalankan: cd rag, lalu py -m jupyter notebook simplerag.ipynb

CONTOH QUERY RAG
query = "Apa saja pengalaman kerja Gilar Sumilar?"

MENJALANKAN KNOWLEDGE-SOURCE ASSISTANT
Notebook agents/agents.ipynb memilih sumber berdasarkan pertanyaan:
- Wikipedia untuk pengetahuan umum
- Arxiv untuk paper dan topik ilmiah
- Retriever FAISS dari dokumentasi resmi LangSmith untuk pertanyaan khusus LangSmith

Jalankan: py -m jupyter notebook agents\agents.ipynb

MODEL YANG DIGUNAKAN
- ChatGoogleGenerativeAI: gemini-3.5-flash-lite (api/app.py, chatbot/app.py)
- ChatGoogleGenerativeAI: gemini-3.8-flash (agents/agents.ipynb, rag/simplerag.ipynb)
- ChatOllama: llama3.2:latest (api/app.py, chatbot/localama.py)
- GoogleGenerativeAIEmbeddings: models/gemini-embedding-001

PAKET UTAMA
fastapi, uvicorn, langserve[all], sse-starlette, langchain>=0.3.27,<0.4,
langchain-core>=0.3.76,<0.4, langchain-community>=0.3.27,<0.4,
langchain-google-genai>=2.1.12,<3, langchain-ollama>=0.3.10,<0.4,
streamlit, arxiv, wikipedia, python-dotenv, requests,
langchain-text-splitters>=0.3.11,<0.4, faiss-cpu, pypdf,
beautifulsoup4, jupyter

SYSTEM PROMPT (dari kode)

1. api/app.py (Gemini - essay):
   "Write me an essay about {topic} with 100 words"

2. api/app.py (Ollama - puisi):
   "Write me a poem about {topic} with 100 words"

3. chatbot/app.py (Gemini chatbot):
   System: "You are a helpful assistant. Respond in the user's language and keep each response to at most 100 words."
   User: "Question: {question}"

4. chatbot/localama.py (Ollama chatbot):
   System: "You are a helpful assistant. Respond in the user's language and keep each response to at most 100 words."
   User: "Question: {question}"

5. agents/agents.ipynb (Router):
   System: "Pilih tepat satu sumber. Gunakan langsmith_docs hanya untuk pertanyaan tentang LangSmith, fitur, dokumentasi, atau API-nya. Gunakan arxiv untuk paper penelitian atau pertanyaan yang membutuhkan literatur ilmiah. Gunakan wikipedia untuk pengetahuan umum. Jangan menjawab pertanyaan; tugasmu hanya memilih sumber."

6. agents/agents.ipynb (Answer):
   System: "Jawab dalam bahasa yang digunakan penanya. Jawab hanya berdasarkan bukti pada konteks. Cantumkan penanda [S1], [S2], dan seterusnya pada klaim yang didukung. Jika konteks tidak cukup untuk menjawab, katakan dengan jelas bahwa informasi tidak ditemukan; jangan menebak atau memakai pengetahuan di luar konteks."

7. rag/simplerag.ipynb (Document chain):
   System: "Jawab pertanyaan hanya berdasarkan konteks berikut. Jika jawaban tidak ada dalam konteks, katakan tidak ditemukan."

CATATAN
Jangan menaruh API key langsung di source code atau commit file .env ke Git.