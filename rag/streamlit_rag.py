# streamlit_rag.py — VERSI AGENTIC + UPLOAD BANYAK PDF + SAVE/LOAD FAISS
# Path dihitung dari lokasi file ini, jadi aplikasi bisa dijalankan
# dari root proyek (py -m streamlit run rag/streamlit_rag.py) maupun
# dari dalam folder rag/ (py -m streamlit run streamlit_rag.py).
# File .env tetap dibaca dari root proyek.
#
# Pengetahuan chatbot berasal dari:
#   1. rag/speech.txt                 (bawaan, jika ada)
#   2. rag/CV-Gilar_Sumilar.pdf       (bawaan, jika ada)
#   3. rag/uploads/*.pdf              (PDF yang di-upload lewat sidebar)
#
# Cara kerja index:
# - Semua file pengetahuan dihitung hash-nya (isi file + model embedding
#   + ukuran chunk).
# - Jika rag/faiss_index/ sudah ada dan hash-nya sama, index DIMUAT dari
#   disk dengan FAISS.load_local(). Dokumen TIDAK di-embedding ulang.
# - Jika belum ada index, atau ada PDF baru/berubah/dihapus, index
#   DIBANGUN ULANG lalu disimpan dengan FAISS.save_local().
# - Jadi embedding dokumen yang mahal hanya terjadi saat pengetahuan
#   berubah, bukan setiap aplikasi restart.
#
# Catatan keamanan:
# - allow_dangerous_deserialization=True hanya aman untuk index FAISS
#   buatanmu sendiri di komputermu. Jangan memuat index dari orang lain
#   yang tidak kamu percayai.
# - Folder rag/uploads/ dan rag/faiss_index/ sebaiknya masuk .gitignore,
#   supaya PDF pribadi dan file index tidak ikut ter-commit ke GitHub.
#
# Yang dipertahankan dari versi agentic sebelumnya:
# - LLM dulu, baru cari dokumen. Sapaan dan pertanyaan identitas dijawab
#   langsung tanpa tool.
# - Loop agent manual dengan llm.bind_tools([search_dokumen]),
#   TANPA langchain.agents (gagal di Python 3.14).
# - Hasil tool ditempel sebagai teks biasa di pesan Human berikutnya,
#   TIDAK mengirim balik functionCall/ToolMessage ke Gemini
#   (perbaikan error thought_signature).
# - Model chat gemini-3.5-flash-lite, embedding
#   models/gemini-embedding-001, retriever k=2, chunk 1000/overlap 200.

import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------

EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVER_K = 2

# Path absolut dari lokasi file ini, BUKAN dari folder tempat perintah
# dijalankan (cwd). File ini ada di <root proyek>/rag/streamlit_rag.py,
# jadi folder rag/ adalah parent-nya dan root proyek satu tingkat di atasnya.
# Dengan begitu aplikasi tetap menemukan speech.txt, CV, uploads,
# faiss_index, dan .env, dari folder mana pun ia dijalankan.
RAG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RAG_DIR.parent
ENV_PATH = PROJECT_ROOT / ".env"
SPEECH_PATH = RAG_DIR / "speech.txt"
CV_PATH = RAG_DIR / "cv-gilar_sumilar-master.pdf"
UPLOAD_DIR = RAG_DIR / "uploads"
INDEX_DIR = RAG_DIR / "faiss_index"
METADATA_PATH = INDEX_DIR / "metadata.json"

load_dotenv(ENV_PATH)


def display_path(path: Path) -> str:
    """Path relatif terhadap root proyek, untuk tampilan, hash, dan metadata.

    Contoh: rag/speech.txt, rag/uploads/dokumen.pdf.
    Memakai path relatif membuat hash index tetap sama walaupun
    folder proyek dipindah ke lokasi lain.
    """
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name

SYSTEM_PROMPT = (
    "Kamu adalah chatbot RAG Gilar, asisten AI yang menjawab "
    "berdasarkan dokumen yang tersedia (speech.txt, CV Gilar, dan "
    "PDF yang di-upload pengguna). "
    "Kamu bukan Gilar, jangan mengaku sebagai dia.\n\n"
    "Kamu punya satu tool: search_dokumen.\n"
    "1. Sapaan atau basa-basi (misalnya halo, hai, selamat pagi): "
    "jawab langsung dengan ramah, tanpa memanggil tool.\n"
    "2. Pertanyaan tentang identitasmu (misalnya siapa kamu, siapa yang menjawab): "
    "jawab langsung bahwa kamu adalah chatbot RAG Gilar, "
    "bukan Gilar sendiri, tanpa memanggil tool.\n"
    "3. Pertanyaan faktual tentang isi dokumen: panggil search_dokumen "
    "dengan kata kunci yang kamu buat dari pertanyaan pengguna, lalu "
    "jawab hanya berdasarkan hasil tool itu. Jangan mengarang.\n"
    "4. Jika hasil tool tidak relevan atau tidak ada jawabannya, katakan: "
    "'Jawaban tidak ditemukan dalam dokumen.'\n"
    "Jawablah dalam Bahasa Indonesia, kecuali pengguna memakai bahasa lain."
)

# Diisi oleh search_dokumen setiap kali tool dipanggil, supaya sumber
# (nama file + halaman) bisa ditampilkan di bawah jawaban.
SEARCH_SOURCES: list[dict] = []

# Vector store aktif. Diisi di main() sebelum chat dimulai.
DB = None


# ---------------------------------------------------------------------------
# File pengetahuan: daftar, hash, upload
# ---------------------------------------------------------------------------

def knowledge_files() -> list[Path]:
    """Semua file yang menjadi pengetahuan chatbot saat ini."""
    files: list[Path] = []
    if SPEECH_PATH.exists():
        files.append(SPEECH_PATH)
    if CV_PATH.exists():
        files.append(CV_PATH)
    if UPLOAD_DIR.exists():
        files.extend(sorted(UPLOAD_DIR.glob("*.pdf")))
        files.extend(sorted(UPLOAD_DIR.glob("*.PDF")))
    # Hilangkan duplikat sambil menjaga urutan.
    seen: set[str] = set()
    unique: list[Path] = []
    for path in files:
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def compute_knowledge_hash(files: list[Path]) -> str:
    """Sidik jari pengetahuan: isi file + model embedding + pengaturan chunk.

    Kalau hash ini sama dengan yang tersimpan di metadata index,
    index lama masih valid dan tidak perlu embedding ulang.
    """
    hasher = hashlib.sha256()
    hasher.update(EMBEDDING_MODEL.encode("utf-8"))
    hasher.update(f"|chunk={CHUNK_SIZE}|overlap={CHUNK_OVERLAP}".encode("utf-8"))
    for path in files:
        hasher.update(f"|file={display_path(path)}|".encode("utf-8"))
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                hasher.update(block)
    return hasher.hexdigest()


def save_uploaded_pdfs(uploaded_files) -> list[str]:
    """Simpan PDF hasil upload ke rag/uploads/. Mengembalikan nama file."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for uploaded in uploaded_files or []:
        # Ambil nama file saja, buang path apa pun dari nama aslinya,
        # supaya file selalu tersimpan di dalam rag/uploads/.
        safe_name = Path(uploaded.name).name
        if Path(safe_name).suffix.lower() != ".pdf":
            continue
        destination = UPLOAD_DIR / safe_name
        destination.write_bytes(uploaded.getvalue())
        saved.append(safe_name)
    return saved


# ---------------------------------------------------------------------------
# Muat dokumen, bangun / muat index FAISS
# ---------------------------------------------------------------------------

def load_documents(files: list[Path]):
    """Baca semua file pengetahuan. Mengembalikan (documents, warnings)."""
    documents = []
    warnings: list[str] = []

    for path in files:
        try:
            if path.suffix.lower() == ".txt":
                loader = TextLoader(str(path), encoding="utf-8")
            else:
                loader = PyPDFLoader(str(path))
            loaded = loader.load()
        except Exception as e:  # PDF rusak / tidak terbaca: lewati, beri tahu.
            warnings.append(f"{path.name}: gagal dibaca ({e})")
            continue

        for doc in loaded:
            doc.metadata["source_name"] = path.name
            doc.metadata["source_path"] = display_path(path)
        documents.extend(loaded)

    return documents, warnings


def make_embeddings(google_api_key: str) -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=google_api_key,
    )


def read_index_metadata() -> dict | None:
    if not METADATA_PATH.exists():
        return None
    try:
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def build_and_save_index(files: list[Path], index_hash: str, google_api_key: str):
    """Embedding semua dokumen, bangun FAISS, simpan ke disk."""
    documents, warnings = load_documents(files)
    if not documents:
        raise RuntimeError(
            "Tidak ada dokumen yang berhasil dimuat. "
            "Pastikan rag/speech.txt, rag/CV-Gilar_Sumilar.pdf, "
            "atau PDF di rag/uploads/ tersedia."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise RuntimeError("Dokumen terbaca, tetapi tidak menghasilkan chunk teks.")

    embeddings = make_embeddings(google_api_key)
    db = FAISS.from_documents(documents=chunks, embedding=embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    db.save_local(str(INDEX_DIR))

    metadata = {
        "knowledge_hash": index_hash,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "files": [display_path(path) for path in files],
        "chunk_count": len(chunks),
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return db, len(chunks), warnings


def load_saved_index(google_api_key: str):
    """Muat index FAISS dari disk, tanpa embedding ulang."""
    embeddings = make_embeddings(google_api_key)
    # Hanya muat index buatanmu sendiri. Lihat catatan keamanan di atas.
    return FAISS.load_local(
        str(INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def get_or_build_vector_store(google_api_key: str, force_rebuild: bool = False):
    """Ambil vector store dari sesi / disk, atau bangun ulang bila perlu.

    Mengembalikan (db, status_teks, warnings).
    """
    files = knowledge_files()
    if not files:
        raise RuntimeError(
            "Tidak ada file pengetahuan. Taruh speech.txt / "
            "CV-Gilar_Sumilar.pdf di folder rag/, atau upload PDF "
            "lewat sidebar."
        )

    index_hash = compute_knowledge_hash(files)

    # 1) Sudah ada di sesi ini dan pengetahuannya tidak berubah.
    if (
        not force_rebuild
        and st.session_state.get("db") is not None
        and st.session_state.get("db_hash") == index_hash
    ):
        return st.session_state["db"], "Index aktif dari sesi ini.", []

    metadata = read_index_metadata()
    index_files_exist = (INDEX_DIR / "index.faiss").exists() and (
        INDEX_DIR / "index.pkl"
    ).exists()

    # 2) Index di disk masih cocok: muat saja, tanpa embedding ulang.
    if (
        not force_rebuild
        and index_files_exist
        and metadata is not None
        and metadata.get("knowledge_hash") == index_hash
    ):
        db = load_saved_index(google_api_key)
        st.session_state["db"] = db
        st.session_state["db_hash"] = index_hash
        chunk_count = metadata.get("chunk_count", "?")
        return (
            db,
            f"Index dimuat dari disk ({chunk_count} chunk), "
            "tanpa embedding ulang.",
            [],
        )

    # 3) Belum ada index / pengetahuan berubah / diminta bangun ulang.
    db, chunk_count, warnings = build_and_save_index(
        files, index_hash, google_api_key
    )
    st.session_state["db"] = db
    st.session_state["db_hash"] = index_hash
    return (
        db,
        f"Index dibangun ulang dan disimpan ({chunk_count} chunk "
        f"dari {len(files)} file).",
        warnings,
    )


# ---------------------------------------------------------------------------
# Tool pencarian dokumen + loop agent manual
# ---------------------------------------------------------------------------

@tool
def search_dokumen(query: str) -> str:
    """Cari potongan dokumen yang relevan dengan pertanyaan.

    Gunakan tool ini HANYA untuk pertanyaan faktual yang jawabannya
    mungkin ada di dokumen (speech.txt, CV Gilar, dan PDF yang
    di-upload), misalnya tentang pengalaman kerja, pendidikan, atau
    isi dokumen. Jangan gunakan untuk sapaan atau pertanyaan tentang
    identitas chatbot.
    """
    if DB is None:
        return "Jawaban tidak ditemukan dalam dokumen."

    retriever = DB.as_retriever(search_kwargs={"k": RETRIEVER_K})
    docs = retriever.invoke(query)
    if not docs:
        return "Jawaban tidak ditemukan dalam dokumen."

    parts: list[str] = []
    for doc in docs:
        source_name = doc.metadata.get("source_name") or Path(
            str(doc.metadata.get("source", "dokumen"))
        ).name
        page = doc.metadata.get("page")
        page_label = f", halaman {int(page) + 1}" if isinstance(page, int) else ""
        SEARCH_SOURCES.append({"file": source_name, "page": page_label})
        parts.append(f"[Sumber: {source_name}{page_label}]\n{doc.page_content}")

    return "\n\n".join(parts)


def run_agent(user_question: str, llm, llm_with_tools):
    """Loop agent manual, maks. 3 langkah tool.

    Mengembalikan (jawaban, daftar_panggilan_tool, daftar_sumber).
    Tidak memakai langchain.agents, supaya jalan di Python 3.14.
    Hasil tool ditempel sebagai teks biasa di pesan Human berikutnya,
    jadi tidak ada functionCall yang perlu di-replay ke Gemini.
    """
    SEARCH_SOURCES.clear()
    tool_calls_made: list[str] = []
    search_results: list[str] = []

    for _step in range(3):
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
            return response.content, tool_calls_made, list(SEARCH_SOURCES)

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
    return final.content, tool_calls_made, list(SEARCH_SOURCES)


# ---------------------------------------------------------------------------
# Tampilan Streamlit
# ---------------------------------------------------------------------------

def render_sidebar(google_api_key: str) -> bool:
    """Sidebar upload + status pengetahuan.

    Mengembalikan True jika index harus dibangun ulang paksa.
    """
    force_rebuild = False

    with st.sidebar:
        st.header("Pengetahuan chatbot")

        uploaded_files = st.file_uploader(
            "Upload PDF pengetahuan (boleh lebih dari 1)",
            type=["pdf"],
            accept_multiple_files=True,
            help=(
                "PDF yang diupload disimpan ke rag/uploads/ dan "
                "ditambahkan ke pengetahuan chatbot, di samping "
                "speech.txt dan CV bawaan."
            ),
        )

        if st.button("Simpan & proses PDF", type="primary"):
            if not uploaded_files:
                st.warning("Pilih minimal 1 file PDF dulu.")
            else:
                saved = save_uploaded_pdfs(uploaded_files)
                if saved:
                    st.success(
                        "PDF tersimpan: " + ", ".join(saved)
                        + ". Index akan diperbarui."
                    )
                    # Pengetahuan berubah, jadi sesi lama tidak dipakai lagi.
                    st.session_state.pop("db", None)
                    st.session_state.pop("db_hash", None)
                    st.rerun()
                else:
                    st.warning("Tidak ada PDF valid yang tersimpan.")

        st.divider()
        st.subheader("File pengetahuan saat ini")
        files = knowledge_files()
        if files:
            for path in files:
                st.write(f"- `{display_path(path)}`")
        else:
            st.write("Belum ada file pengetahuan.")

        st.divider()
        if st.button("Bangun ulang index"):
            force_rebuild = True

        confirm_delete = st.checkbox(
            "Saya yakin mau menghapus semua PDF upload + index"
        )
        if st.button("Hapus PDF upload + index", disabled=not confirm_delete):
            if UPLOAD_DIR.exists():
                shutil.rmtree(UPLOAD_DIR)
            if INDEX_DIR.exists():
                shutil.rmtree(INDEX_DIR)
            st.session_state.pop("db", None)
            st.session_state.pop("db_hash", None)
            st.success(
                "PDF upload dan index dihapus. Pengetahuan bawaan "
                "(speech.txt dan CV) tetap dipakai."
            )
            st.rerun()

        st.caption(
            "Index FAISS disimpan di rag/faiss_index/. Selama file "
            "pengetahuan tidak berubah, aplikasi berikutnya memuat "
            "index dari disk tanpa embedding ulang."
        )

    return force_rebuild


def main() -> None:
    global DB

    st.set_page_config(page_title="RAG Chatbot - Gilar", page_icon=":books:")
    st.title("RAG Chatbot (Google Gemini + FAISS) — Agentic")

    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        st.error("GOOGLE_API_KEY belum diatur. Tambahkan ke file .env di root proyek.")
        st.stop()
    os.environ["GOOGLE_API_KEY"] = google_api_key

    force_rebuild = render_sidebar(google_api_key)

    try:
        with st.spinner("Menyiapkan index pengetahuan..."):
            DB, status_text, warnings = get_or_build_vector_store(
                google_api_key,
                force_rebuild=force_rebuild,
            )
    except Exception as e:
        st.error(f"Gagal menyiapkan vector store: {e}")
        st.stop()

    st.caption(f"📚 {status_text}")
    for warning in warnings:
        st.warning(warning)

    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, google_api_key=google_api_key)
    llm_with_tools = llm.bind_tools([search_dokumen])

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("caption"):
                st.caption(message["caption"])

    if prompt := st.chat_input("Ketik pertanyaan Anda..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Berpikir..."):
                try:
                    t_total = time.perf_counter()
                    answer, tool_calls_made, sources = run_agent(
                        prompt, llm, llm_with_tools
                    )
                    t_all = time.perf_counter() - t_total

                    st.markdown(answer)

                    caption_parts: list[str] = []
                    if tool_calls_made:
                        caption_parts.append(
                            f"🔧 Tool dipakai: {', '.join(tool_calls_made)}"
                        )
                    else:
                        caption_parts.append(
                            "🔧 Tool tidak dipakai — dijawab langsung oleh LLM."
                        )

                    if sources:
                        # Hilangkan sumber duplikat, jaga urutannya.
                        seen_sources: set[str] = set()
                        source_labels: list[str] = []
                        for source in sources:
                            label = f"{source['file']}{source['page']}"
                            if label not in seen_sources:
                                seen_sources.add(label)
                                source_labels.append(label)
                        caption_parts.append(
                            "📄 Sumber: " + "; ".join(source_labels)
                        )

                    caption_parts.append(f"⏱ Total: {t_all:.2f} dtk")
                    caption = "  \n".join(caption_parts)
                    st.caption(caption)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "caption": caption,
                        }
                    )
                    print(
                        f"[TIMER] TOTAL pertanyaan (agentic): {t_all:.2f} detik",
                        flush=True,
                    )
                except Exception as e:
                    st.error(f"Terjadi kesalahan: {e}")


if __name__ == "__main__":
    main()
