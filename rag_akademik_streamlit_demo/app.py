import html
import json
import os
import re
from pathlib import Path

import streamlit as st
from groq import Groq
from rank_bm25 import BM25Okapi


CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;700;800&display=swap');
.stApp, .stApp p, .stApp li, .stApp button, .stApp textarea, .stApp h1, .stApp h2, .stApp h3
  {font-family:'Plus Jakarta Sans',sans-serif}
.stApp {background:#F6F7FC}
.block-container {max-width:980px; padding-top:3.5rem}
section[data-testid="stSidebar"] {background:#EEF0FF}
.hero {background:linear-gradient(120deg,#1E3A8A,#4F46E5 55%,#7C3AED); border-radius:24px; padding:30px}
.hero h1 {color:#fff; margin:0; padding:0; font-size:clamp(1.8rem,5vw,2.7rem); font-weight:800}
.hero p {color:#E0E7FF; margin:10px 0 0; max-width:65ch}
.stats {display:flex; flex-wrap:wrap; gap:12px; margin:14px 0}
.stat {flex:1 1 160px; background:#fff; border-radius:16px; padding:14px; border-top:4px solid;
  box-shadow:0 4px 14px rgba(30,58,138,.08); color:#475569; font-size:.85rem; transition:transform .2s}
.stat:hover, .card:hover {transform:translateY(-2px)}
.stat b {display:block; color:#0F172A; font-size:1.3rem; overflow-wrap:anywhere}
.card {background:#fff; border:1px solid #E2E8F0; border-left:5px solid; border-radius:14px;
  padding:10px 14px; margin-bottom:10px; color:#0F172A; transition:transform .2s; overflow-wrap:anywhere}
.card small {display:block; color:#475569}
.card summary {cursor:pointer; color:#4338CA; font-weight:700}
[data-testid="stChatMessage"] {background:#fff; border:1px solid #E2E8F0; border-radius:18px; line-height:1.7}
[class*="st-key-user_"] [data-testid="stChatMessage"] {background:#E0E7FF; border-color:#C7D2FE}
.stButton button {width:100%; min-height:76px; border-radius:14px}
@media (prefers-reduced-motion:reduce) {* {transition:none!important}}
</style>"""

COLORS = {
    "permendikbudristek_53_2023": "#F97316",
    "permendikti_saintek_39_2025": "#2563EB",
    "permendikti_saintek_10_2026": "#7C3AED",
}

EXAMPLES = [
    "Apa kewajiban perguruan tinggi dalam penjaminan mutu?",
    "Bagaimana bentuk penilaian hasil belajar mahasiswa?",
    "Berapa beban belajar program sarjana?",
    "Apa yang diubah dalam Permendikti Saintek Nomor 10 Tahun 2026?",
]

def esc(value):
    return html.escape(str(value)).replace("$", "&#36;").replace("\r", "").replace("\n", "<br>")

def card(doc_id, body):
    return f'<div class="card" style="border-left-color:{COLORS.get(doc_id, "#06B6D4")}">{body}</div>'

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

def show_sources(sources):
    with st.expander(f"Lihat {len(sources)} sumber yang ditemukan"):
        for i, src in enumerate(sources, 1):
            doc_id = src.get("document_id")
            st.markdown(card(doc_id,
                f"<b>[S{i}] {esc(doc_label(doc_id))}</b>"
                f"<small>Pasal {esc(src.get('article', '-'))}, halaman PDF "
                f"{esc(src.get('page_start', '?'))}-{esc(src.get('page_end', '?'))}, "
                f"skor BM25 {src.get('_score', 0):.2f}</small>"
                f"<details><summary>Baca teks sumber</summary>{esc(src.get('text', ''))}</details>"),
                unsafe_allow_html=True)

def ask(text):
    st.session_state.pending = text

st.markdown(CSS, unsafe_allow_html=True)
api_key = None
try:
    api_key = st.secrets.get("GROQ_API_KEY", None)
except Exception:
    api_key = os.getenv("GROQ_API_KEY")

try:
    rows, bm25 = load_retriever()
except Exception as exc:
    st.error(f"Gagal memuat korpus: {exc}")
    st.stop()

with st.sidebar:
    st.header("📚 RAG Akademik")
    st.caption("Pencarian peraturan pendidikan tinggi")
    model = st.selectbox(
        "Model generator",
        ["llama-3.3-70b-versatile", "openai/gpt-oss-20b"],
        index=0,
    )
    top_k = st.slider("Jumlah sumber yang diambil", 3, 8, 5)
    st.divider()
    st.markdown("**Korpus dokumen**")
    for doc_id, d in DOCS.items():
        count = sum(row.get("document_id") == doc_id for row in rows)
        note = f"{count} potongan terindeks" if count else "Belum ada di korpus"
        st.markdown(card(doc_id, f"<b>{d['title']}</b><small>{d['status']}</small><small>{note}</small>"),
                    unsafe_allow_html=True)
    st.caption("Jangan memasukkan API key ke kode atau repository GitHub.")

indexed = len({row.get("document_id") for row in rows})
stats = [("Potongan dokumen", len(rows), "#2563EB"), ("Dokumen terindeks", indexed, "#7C3AED"),
         ("Model generator", model.split("/")[-1], "#06B6D4"), ("Sumber per pertanyaan", top_k, "#F97316")]
st.markdown(
    '<div class="hero"><h1>Telusuri peraturan pendidikan tinggi</h1>'
    "<p>Asisten pencarian peraturan pendidikan tinggi Indonesia, lengkap dengan pasal sumbernya.</p></div>"
    '<div class="stats">'
    + "".join(f'<div class="stat" style="border-top-color:{c}">{k}<b>{esc(v)}</b></div>' for k, v, c in stats)
    + "</div>",
    unsafe_allow_html=True,
)
st.info(
    "Versi demonstrasi: retrieval menggunakan BM25 pada chunk artikel/pasal "
    "hasil eksperimen. Generasi jawaban menggunakan Groq API. Versi ini "
    "belum mereplikasi pipeline Hybrid BM25 + BGE-M3 + RRF + reranker + "
    "Qwen2.5-7B secara penuh."
    , icon="🧪")

if not api_key:
    st.warning(
        "API key belum dikonfigurasi. Tambahkan GROQ_API_KEY melalui "
        "Streamlit Cloud → App settings → Secrets."
    )

st.success(f"Korpus siap: {len(rows)} potongan dokumen artikel/pasal.", icon="✅")

if "messages" not in st.session_state:
    st.session_state.messages = []

question = st.chat_input("Contoh: Apa kewajiban perguruan tinggi dalam penjaminan mutu?")
question = question or st.session_state.pop("pending", None)

if not st.session_state.messages and not question:
    st.subheader("Halo, mau cari ketentuan apa?")
    st.write("Tanyakan isi peraturan, lalu periksa pasal yang dipakai sebagai sumber jawaban.")
    cols = st.columns(2)
    for i, text in enumerate(EXAMPLES):
        cols[i % 2].button(text, key=f"ex_{i}", on_click=ask, args=(text,))

for n, message in enumerate(st.session_state.messages):
    with st.container(key=f"{message['role']}_{n}"):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                show_sources(message["sources"])

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.container(key=f"user_{len(st.session_state.messages)}"):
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
            show_sources(results)
    st.session_state.messages.append(
        {"role": "assistant", "content": response_text, "sources": results}
    )

st.markdown(
    '<div style="border-top:1px solid #E2E8F0; margin-top:40px; padding-top:20px; '
    'text-align:center; color:#475569; font-size:.9rem; line-height:1.9">'
    "RAG Akademik · Final Project · Universitas Muhammadiyah Malang · 2026<br>"
    "Ahmad Rifky Perdana · Hilmi Haidar Anwar · Agus Eko Minarno<br>"
    "Hasil penelitian akademik, bukan nasihat hukum. Periksa sumber resmi sebelum mengambil keputusan."
    "</div>",
    unsafe_allow_html=True,
)
