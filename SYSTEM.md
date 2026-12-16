SISTEM: Proyek ChatBot, LangServe API & RAG (LangChain)

DESCRIPSI
Proyek ini berisi implementasi chatbot berbasis LangChain menggunakan model lokal (Ollama Llama 3.2) dan cloud (Google Gemini), backend API menggunakan FastAPI & LangServe, antarmuka Streamlit, serta contoh Retrieval-Augmented Generation (RAG) dengan PDF dan FAISS.

STRUKTUR DIREKTORI
Buat ChatBot/
├── api/
│   ├── app.py          # FastAPI backend server dengan rute LangServe (/gemini & /ollama)
│   ├── client.py       # Streamlit client untuk berinteraksi dengan LangServe API
│   └── cline.py        # Salinan client streamlit (legacy, rute /essay & /poem - jangan dipakai)
├── chatbot/
│   ├── app.py          # Antarmuka chatbot Streamlit langsung dengan Google Gemini
│   ├── localama.py     # Antarmuka chatbot Streamlit langsung dengan Ollama (Llama 3.2)
│   └── requirements.txt
├── rag/
│   ├── simplerag.ipynb      # Contoh RAG sederhana: load, split, embedding, pencarian dokumen
│   ├── streamlit_rag.py     # Web RAG agentic (Streamlit): upload PDF, save/load FAISS
│   ├── cv-gilar-sumilar-master.pdf
│   ├── speech.txt
│   ├── uploads/             # Folder PDF hasil upload via sidebar (otomatis, masuk .gitignore)
│   └── faiss_index/         # Index FAISS tersimpan (otomatis, masuk .gitignore)
├── agents/
│   └── agents.ipynb    # Assistant dengan routing Wikipedia, Arxiv, dan LangSmith
├── .env                # File konfigurasi API Key (Google, LangChain)
├── .gitignore          # Mengabaikan .env, rag/uploads/, rag/faiss_index/
├── requirements.txt    # Daftar dependensi lengkap proyek
├── SYSTEM.md           # Dokumentasi sistem plain text (file ini)
├── FLOW_RAG.txt        # Diagram alur RAG (plain text)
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
Buka http://localhost:8501

Opsi 5: RAG Chatbot Agentic (Streamlit Web)
py -m streamlit run rag\streamlit_rag.py
Buka http://localhost:8501
Catatan: jalankan dari root proyek. Path di kode dihitung dari lokasi file,
.env dibaca dari root proyek. Upload PDF lewat sidebar (multi-file).

RUTE API LANG SERVE

- /gemini : Pembuatan essay menggunakan Google Gemini (model: gemini-3.5-flash-lite)
- /ollama : Pembuatan puisi menggunakan Ollama Llama 3.2 (model: llama3.2:latest)

MENJALANKAN CONTOH RAG

A. Notebook rag/simplerag.ipynb (RAG sederhana, Document Chain):
- Memuat teks dari speech.txt
- Memuat dokumen PDF menggunakan PyPDFLoader
- Memuat konten web menggunakan WebBaseLoader
- Memecah dokumen menjadi chunk (1000 karakter, overlap 200)
- Membuat embedding menggunakan Google Gemini (models/gemini-embedding-001)
- Menyimpan dan mencari dokumen dengan FAISS (hanya 15 chunk pertama)
- Mengambil konteks melalui Retriever, memprosesnya dengan Document Chain, dan menghasilkan jawaban melalui model chat Gemini (gemini-3.8-flash)

Jalankan: cd rag, lalu py -m jupyter notebook simplerag.ipynb

B. Web rag/streamlit_rag.py (RAG agentic):
- LLM (gemini-3.5-flash-lite) dulu, baru panggil tool search_dokumen bila perlu.
  Sapaan dan pertanyaan identitas dijawab langsung tanpa tool.
- Loop agent manual dengan llm.bind_tools([search_dokumen]), TANPA
  langchain.agents (gagal di Python 3.14). Hasil tool ditempel sebagai
  teks biasa, tidak mengirim balik functionCall ke Gemini.
- Sumber pengetahuan: rag/speech.txt, rag/cv-gilar-sumilar-master.pdf,
  dan PDF yang di-upload lewat sidebar (rag/uploads/).
- Embedding models/gemini-embedding-001, chunk 1000/overlap 200, retriever k=2.
- Index FAISS disimpan di rag/faiss_index/ dengan metadata.json berisi
  hash pengetahuan. Hash sama: muat dari disk. Berubah: bangun ulang.
- Folder rag/uploads/ dan rag/faiss_index/ masuk .gitignore.

Jalankan: py -m streamlit run rag\streamlit_rag.py

CONTOH QUERY RAG
query = "Apa saja pengalaman kerja Gilar Sumilar?"

MENJALANKAN KNOWLEDGE-SOURCE ASSISTANT
Notebook agents/agents.ipynb memilih sumber berdasarkan pertanyaan:

- Wikipedia untuk pengetahuan umum
- Arxiv untuk paper dan topik ilmiah
- Retriever FAISS dari dokumentasi resmi LangSmith untuk pertanyaan khusus LangSmith

Jalankan: py -m jupyter notebook agents\agents.ipynb

MODEL YANG DIGUNAKAN

- ChatGoogleGenerativeAI: gemini-3.5-flash-lite (api/app.py, chatbot/app.py, rag/streamlit_rag.py)
- ChatGoogleGenerativeAI: gemini-3.8-flash (agents/agents.ipynb, rag/simplerag.ipynb)
- ChatOllama: llama3.2:latest (api/app.py, chatbot/localama.py)
- GoogleGenerativeAIEmbeddings: models/gemini-embedding-001 (semua jalur RAG & agents)
  Catatan: notebook simplerag.ipynb menulis model tanpa prefix "models/",
  hasilnya sama. Tidak ada embedding HuggingFace di proyek ini.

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

8. rag/streamlit_rag.py (System prompt agentic):
   "Kamu adalah chatbot RAG Gilar, asisten AI yang menjawab berdasarkan dokumen yang tersedia (speech.txt, CV Gilar, dan PDF yang di-upload pengguna). Kamu bukan Gilar, jangan mengaku sebagai dia.

   Kamu punya satu tool: search_dokumen.
   1. Sapaan atau basa-basi (misalnya halo, hai, selamat pagi): jawab langsung dengan ramah, tanpa memanggil tool.
   2. Pertanyaan tentang identitasmu (misalnya siapa kamu, siapa yang menjawab): jawab langsung bahwa kamu adalah chatbot RAG Gilar, bukan Gilar sendiri, tanpa memanggil tool.
   3. Pertanyaan faktual tentang isi dokumen: panggil search_dokumen dengan kata kunci yang kamu buat dari pertanyaan pengguna, lalu jawab hanya berdasarkan hasil tool itu. Jangan mengarang.
   4. Jika hasil tool tidak relevan atau tidak ada jawabannya, katakan: 'Jawaban tidak ditemukan dalam dokumen.'
   Jawablah dalam Bahasa Indonesia, kecuali pengguna memakai bahasa lain."

   Tool search_dokumen(query): mencari chunk relevan (k=2) dari FAISS dan
   mengembalikan teks berisi sumber [Sumber: nama-file, halaman N]. Dipakai
   HANYA untuk pertanyaan faktual tentang isi dokumen.

CATATAN
Jangan menaruh API key langsung di source code atau commit file .env ke Git.
Folder rag/uploads/ dan rag/faiss_index/ serta file .env masuk .gitignore.
Diagram alur: lihat FLOW_RAG.txt.
