import json
import os
import re
from pathlib import Path

import streamlit as st
from groq import Groq
from rank_bm25 import BM25Okapi

APP_DIR = Path(__file__).parent
CHUNK_PATH = APP_DIR / "data" / "current_article_chunks.jsonl"

DOCS = {
    "permendikbudristek_53_2023": {
        "title": "Permendikbudristek Nomor 53 Tahun 2023",
        "status": "Peraturan sebelumnya (historis/digantikan)"
    },
    "permendikti_saintek_39_2025": {
        "title": "Permendikti Saintek Nomor 39 Tahun 2025",
        "status": "Peraturan dasar"
    },
    "permendikti_saintek_10_2026": {
        "title": "Permendikti Saintek Nomor 10 Tahun 2026",
        "status": "Perubahan atas Permendikti Saintek Nomor 39 Tahun 2025"
    },
}

st.set_page_config(
    page_title="RAG Akademik",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def load_retriever():
    if not CHUNK_PATH.exists():
        raise FileNotFoundError(f"File korpus tidak ditemukan: {CHUNK_PATH}")
    rows = []
    with CHUNK_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    tokenized = [tokenize(row.get("text", "")) for row in rows]
    return rows, BM25Okapi(tokenized)

def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+", (text or "").lower())

def retrieve(question, rows, bm25, top_k=5):
    query_tokens = tokenize(question)
    scores = bm25.get_scores(query_tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    results = []
    for idx in ranked[:top_k]:
        row = rows[idx]
        results.append({**row, "_score": float(scores[idx])})
    return results

def doc_label(doc_id):
    return DOCS.get(doc_id, {}).get("title", doc_id)

def make_context(results):
    blocks = []
    for i, item in enumerate(results, 1):
        doc_id = item.get("document_id", "Dokumen tidak diketahui")
        article = item.get("article", "-")
        page_start = item.get("page_start", "?")
        page_end = item.get("page_end", page_start)
        blocks.append(
            f"[S{i}]\n"
            f"Dokumen: {doc_label(doc_id)}\n"
            f"Pasal: {article}\n"
            f"Halaman PDF: {page_start}-{page_end}\n"
            f"Isi:\n{item.get('text', '')}"
        )
    return "\n\n---\n\n".join(blocks)

def answer_with_groq(question, results, api_key, model):
    client = Groq(api_key=api_key)
    context = make_context(results)
    system_prompt = """
Kamu adalah asisten RAG akademik yang menjawab pertanyaan tentang peraturan
pendidikan tinggi Indonesia. Jawab dalam bahasa Indonesia yang jelas dan
langsung. Gunakan HANYA konteks sumber yang diberikan. Jangan mengarang isi,
nomor pasal, halaman, atau status hukum. Jika konteks tidak cukup untuk
menjawab, katakan bahwa informasi belum ditemukan dalam potongan dokumen
yang tersedia dan sarankan pengguna memperjelas pertanyaan.

Setiap klaim substantif harus diberi sitasi [S1], [S2], dan seterusnya sesuai
sumber yang mendukung. Bedakan peraturan dasar, peraturan perubahan, dan
peraturan historis jika relevan. Jangan menyatakan suatu aturan masih berlaku
secara pasti hanya berdasarkan potongan teks; jelaskan status dokumen sesuai
metadata yang disediakan.
"""
    user_prompt = f"""PERTANYAAN:
{question}

METADATA DOKUMEN:
{json.dumps(DOCS, ensure_ascii=False)}

KONTEKS HASIL RETRIEVAL:
{context}

Berikan jawaban berdasarkan konteks tersebut dan sertakan sitasi [S#]."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        max_completion_tokens=900,
    )
    return response.choices[0].message.content or "Maaf, model tidak menghasilkan jawaban."

st.title("📚 RAG Akademik")
st.caption("Asisten pencarian peraturan pendidikan tinggi Indonesia")
st.info(
    "Versi demonstrasi: retrieval menggunakan BM25 pada chunk artikel/pasal "
    "hasil eksperimen. Generasi jawaban menggunakan Groq API. Versi ini "
    "belum mereplikasi pipeline Hybrid BM25 + BGE-M3 + RRF + reranker + "
    "Qwen2.5-7B secara penuh."
)

with st.sidebar:
    st.header("Pengaturan")
    model = st.selectbox(
        "Model generator",
        ["llama-3.3-70b-versatile", "openai/gpt-oss-20b"],
        index=0,
    )
    top_k = st.slider("Jumlah sumber yang diambil", 3, 8, 5)
    st.divider()
    st.markdown("**Korpus dokumen**")
    for d in DOCS.values():
        st.markdown(f"- {d['title']}  \n  _{d['status']}_")
    st.caption("Jangan memasukkan API key ke kode atau repository GitHub.")

api_key = None
try:
    api_key = st.secrets.get("GROQ_API_KEY", None)
except Exception:
    api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.warning(
        "API key belum dikonfigurasi. Tambahkan GROQ_API_KEY melalui "
        "Streamlit Cloud → App settings → Secrets."
    )

try:
    rows, bm25 = load_retriever()
except Exception as exc:
    st.error(f"Gagal memuat korpus: {exc}")
    st.stop()

st.success(f"Korpus siap: {len(rows)} potongan dokumen artikel/pasal.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Lihat sumber yang ditemukan"):
                for i, src in enumerate(message["sources"], 1):
                    st.markdown(
                        f"**[S{i}] {doc_label(src.get('document_id'))}**  \n"
                        f"Pasal {src.get('article', '-')} · "
                        f"Halaman PDF {src.get('page_start', '?')}-"
                        f"{src.get('page_end', '?')}"
                    )
                    st.caption((src.get("text", "")[:1100] + "…")
                               if len(src.get("text", "")) > 1100
                               else src.get("text", ""))

question = st.chat_input("Contoh: Apa kewajiban perguruan tinggi dalam penjaminan mutu?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Mencari pasal yang relevan dan menyusun jawaban..."):
            results = retrieve(question, rows, bm25, top_k=top_k)
            if not api_key:
                response_text = (
                    "Korpus berhasil ditelusuri, tetapi jawaban AI belum dapat "
                    "dibuat karena GROQ_API_KEY belum dikonfigurasi."
                )
            else:
                try:
                    response_text = answer_with_groq(question, results, api_key, model)
                except Exception as exc:
                    response_text = f"Gagal menghubungi Groq API: {exc}"
            st.markdown(response_text)
            with st.expander("Lihat sumber yang ditemukan"):
                for i, src in enumerate(results, 1):
                    st.markdown(
                        f"**[S{i}] {doc_label(src.get('document_id'))}**  \n"
                        f"Pasal {src.get('article', '-')} · "
                        f"Halaman PDF {src.get('page_start', '?')}-"
                        f"{src.get('page_end', '?')}"
                    )
                    st.caption((src.get("text", "")[:1100] + "…")
                               if len(src.get("text", "")) > 1100
                               else src.get("text", ""))
    st.session_state.messages.append(
        {"role": "assistant", "content": response_text, "sources": results}
    )
