# Proyek ChatBot, LangServe API & RAG (LangChain)

Proyek ini berisi implementasi chatbot berbasis **LangChain** menggunakan model lokal (**Ollama Llama 3.2**) dan cloud (**Google Gemini**), backend API menggunakan **FastAPI & LangServe**, antarmuka **Streamlit**, serta contoh **Retrieval-Augmented Generation (RAG)** dengan PDF dan FAISS.

---

## Struktur Direktori

```text
Buat ChatBot/
├── api/
│   ├── app.py          # FastAPI backend server dengan rute LangServe (/gemini & /ollama)
│   ├── client.py       # Streamlit client untuk berinteraksi dengan LangServe API
│   └── cline.py        # Salinan client streamlit (legacy, rute /essay & /poem — jangan dipakai)
├── chatbot/
│   ├── app.py          # Antarmuka chatbot Streamlit langsung dengan Google Gemini
│   ├── localama.py     # Antarmuka chatbot Streamlit langsung dengan Ollama (Llama 3.2)
│   └── requirements.txt
├── rag/
│   ├── simplerag.ipynb      # Contoh RAG sederhana: load, split, embedding, dan pencarian dokumen
│   ├── streamlit_rag.py     # Web RAG agentic (Streamlit): upload PDF, save/load FAISS, tool search_dokumen
│   ├── cv-gilar-sumilar-master.pdf
│   ├── speech.txt
│   ├── uploads/             # Folder PDF hasil upload via sidebar (dibuat otomatis, masuk .gitignore)
│   └── faiss_index/         # Index FAISS tersimpan (dibuat otomatis, masuk .gitignore)
├── agents/
│   └── agents.ipynb    # Assistant dengan routing Wikipedia, Arxiv, dan LangSmith
├── .env                # File konfigurasi API Key (Google, LangChain)
├── .gitignore          # Mengabaikan .env, rag/uploads/, rag/faiss_index/
├── requirements.txt    # Daftar dependensi lengkap proyek
├── SYSTEM.md           # Dokumentasi sistem plain text
├── FLOW_RAG.txt        # Diagram alur RAG (plain text)
└── README.md           # Petunjuk penggunaan proyek
```

---

## Prasyarat Sistem

1. **Python 3.10+** (sudah diuji pada Python 3.14).
2. **Ollama**:
   - Pastikan Ollama telah terinstal dan berjalan di sistem Anda.
   - Unduh model `llama3.2` melalui terminal jika belum:
     ```bash
     ollama pull llama3.2
     ```
3. **Google Gemini API Key**:
   - Dapatkan API key dari [Google AI Studio](https://aistudio.google.com/).
4. **LangChain API Key** _(opsional)_:
   - Untuk pelacakan prompt & evaluasi via LangSmith.

---

## Instalasi & Konfigurasi

### 1. Instal Dependensi

Jalankan perintah berikut di terminal:

```powershell
py -m pip install -r requirements.txt
```

### 2. Atur Environment Variables (`.env`)

Buat atau sesuaikan file `.env` di folder root proyek dengan isi:

```env
GOOGLE_API_KEY=your_google_api_key_here
LANGCHAIN_API_KEY=your_langchain_api_key_here
```

> Jangan menaruh API key langsung di source code atau commit file `.env` ke Git.

---

## Cara Menjalankan Aplikasi

### Opsi 1: Chatbot Lokal Ollama (Streamlit Langsung)

Menjalankan chatbot interaktif menggunakan model lokal Ollama (Llama 3.2):

```powershell
py -m streamlit run chatbot\localama.py
```

> Buka browser di `http://localhost:8501`.

---

### Opsi 2: Chatbot Google Gemini (Streamlit Langsung)

Menjalankan chatbot menggunakan model Google Gemini:

```powershell
py -m streamlit run chatbot\app.py
```

> Buka browser di `http://localhost:8501`.

---

### Opsi 3: Menjalankan API Server LangServe (FastAPI Backend)

Backend ini menyajikan rute Runnable LangChain:

- `/gemini` : Pembuatan essay menggunakan Google Gemini (`gemini-3.5-flash-lite`)
- `/ollama` : Pembuatan puisi menggunakan Ollama Llama 3.2 (`llama3.2:latest`)

Jalankan server API:

```powershell
py api\app.py
```

- Server API aktif di: `http://localhost:8000`
- Swagger UI / Dokumentasi API: `http://localhost:8000/docs`
- LangServe Playground Ollama: `http://localhost:8000/ollama/playground/`
- LangServe Playground Gemini: `http://localhost:8000/gemini/playground/`

---

### Opsi 4: Menjalankan Client Streamlit untuk LangServe

Saat server API (`py api\app.py`) sedang aktif, buka terminal baru lalu jalankan client:

```powershell
py -m streamlit run api\client.py
```

Aplikasi client akan terhubung ke backend FastAPI di port `8000`.

---

## Menjalankan Contoh RAG

Contoh RAG tersedia di [rag/simplerag.ipynb](rag/simplerag.ipynb). Notebook ini mendemonstrasikan:

- Memuat teks dari `speech.txt`.
- Memuat dokumen PDF menggunakan `PyPDFLoader`.
- Memuat konten web menggunakan `WebBaseLoader`.
- Memecah dokumen menjadi chunk berukuran 1000 karakter dengan overlap 200 karakter.
- Membuat embedding menggunakan Google Gemini (`models/gemini-embedding-001`).
- Menyimpan dan mencari dokumen dengan FAISS (hanya 15 chunk pertama yang diindeks di notebook ini).
- Mengambil konteks melalui Retriever, memprosesnya dengan Document Chain, dan menghasilkan jawaban melalui model chat Gemini (`gemini-3.8-flash`).

Pastikan file `.env` berisi `GOOGLE_API_KEY`, kemudian jalankan notebook:

```powershell
cd rag
py -m jupyter notebook simplerag.ipynb
```

Jalankan cell notebook dari atas ke bawah. Menjalankan Jupyter dari folder `rag/` membuat file `speech.txt` dan `cv-gilar-sumilar-master.pdf` dapat ditemukan relatif terhadap notebook.

Contoh query pada notebook:

```python
query = "Apa saja pengalaman kerja Gilar Sumilar?"
```

---

### Opsi 5: RAG Chatbot Agentic (Streamlit Web)

Antarmuka web RAG di [rag/streamlit_rag.py](rag/streamlit_rag.py) menggunakan pola **agentic**: LLM (`gemini-3.5-flash-lite`) memutuskan sendiri apakah perlu memanggil tool `search_dokumen` untuk mencari di dokumen, atau menjawab langsung untuk sapaan/identitas. Loop agent ditulis manual dengan `llm.bind_tools` (tanpa `langchain.agents`, agar tetap jalan di Python 3.14).

- Sumber pengetahuan: `rag/speech.txt`, `rag/cv-gilar-sumilar-master.pdf`, dan PDF yang di-upload lewat sidebar (disimpan di `rag/uploads/`).
- Embedding: `models/gemini-embedding-001`, chunk 1000/overlap 200, retriever `k=2`.
- Index FAISS disimpan di `rag/faiss_index/` dan dicache berdasarkan hash isi file pengetahuan. Jika pengetahuan tidak berubah, index dimuat dari disk tanpa embedding ulang; jika berubah, index dibangun ulang dan disimpan lagi.
- Folder `rag/uploads/` dan `rag/faiss_index/` masuk `.gitignore` (file pribadi/buatan runtime, jangan di-commit).

Jalankan dari direktori utama proyek (path di dalam kode dihitung dari lokasi file, `.env` dibaca dari root proyek):

```powershell
py -m streamlit run rag\streamlit_rag.py
```

> Buka browser di `http://localhost:8501`. Di sidebar Anda bisa meng-upload PDF, melihat daftar file pengetahuan, membangun ulang index, atau menghapus PDF upload + index.

---

## 🤖 Menjalankan Knowledge-source Assistant

Notebook [agents/agents.ipynb](agents/agents.ipynb) memilih sumber berdasarkan pertanyaan:

- Wikipedia untuk pengetahuan umum.
- Arxiv untuk paper dan topik ilmiah.
- Retriever FAISS dari dokumentasi resmi LangSmith untuk pertanyaan khusus LangSmith.

Jawaban dibuat hanya dari hasil pencarian dan menampilkan referensi. Notebook memerlukan `GOOGLE_API_KEY` untuk routing, pembuatan jawaban, dan embedding dokumentasi; akses internet dibutuhkan untuk sumber-sumber tersebut.

Jalankan dari direktori utama proyek:

```powershell
py -m jupyter notebook agents\agents.ipynb
```

## Paket Utama yang Digunakan

- **langchain** & **langchain-core**
- **langserve[all]** & **sse-starlette**
- **fastapi** & **uvicorn**
- **streamlit**
- **langchain-ollama**
- **langchain-google-genai**
- **langchain-community**
- **langchain-text-splitters**
- **FAISS**
- **PyPDF**
- **Beautiful Soup**
- **Wikipedia** & **Arxiv**
- **python-dotenv**
