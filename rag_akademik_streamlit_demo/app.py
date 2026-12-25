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
        "status": "Peraturan sebelumnya (historis/digantikan)",
        "tag": "Historis",
    },
    "permendikti_saintek_39_2025": {
        "title": "Permendikti Saintek Nomor 39 Tahun 2025",
        "status": "Peraturan dasar",
        "tag": "Peraturan dasar",
    },
    "permendikti_saintek_10_2026": {
        "title": "Permendikti Saintek Nomor 10 Tahun 2026",
        "status": "Perubahan atas Permendikti Saintek Nomor 39 Tahun 2025",
        "tag": "Perubahan",
    },
}

st.set_page_config(
    page_title="RAG Akademik | Asisten Regulasi",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual system ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --bg: #080d18;
        --panel: #101827;
        --panel-2: #131f31;
        --line: rgba(148, 163, 184, .16);
        --muted: #94a3b8;
        --text: #e8eef8;
        --blue: #60a5fa;
        --cyan: #67e8f9;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 72% 0%, rgba(37, 99, 235, .13), transparent 34%),
            linear-gradient(180deg, #080d18 0%, #0a1020 100%);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: rgba(8, 13, 24, .78);
        border-bottom: 1px solid var(--line);
    }
    [data-testid="stToolbar"] { right: 1rem; }
    [data-testid="stSidebar"] {
        background: #0b1322;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #cbd5e1;
    }
    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif !important;
        letter-spacing: -.035em;
        color: #f8fafc;
    }
    .block-container {
        max-width: 1450px;
        padding-top: 2.2rem;
        padding-bottom: 4rem;
    }
    .brand-row {
        display: flex; align-items: center; gap: 13px;
        margin-bottom: 1.8rem;
    }
    .brand-mark {
        width: 48px; height: 48px; border-radius: 15px;
        display: flex; align-items: center; justify-content: center;
        font-size: 24px;
        background: linear-gradient(145deg, #2563eb, #0891b2);
        box-shadow: 0 10px 30px rgba(37,99,235,.25);
    }
    .brand-title {
        font: 800 25px 'Manrope', sans-serif;
        color: #f8fafc; line-height: 1.15;
    }
    .brand-subtitle {
        color: #94a3b8; font-size: 12px; margin-top: 4px;
        letter-spacing: .04em;
    }
    .eyebrow {
        color: #7dd3fc; text-transform: uppercase;
        letter-spacing: .16em; font-size: 10px; font-weight: 800;
        margin-bottom: 10px;
    }
    .hero {
        padding: 30px 32px;
        border: 1px solid rgba(96,165,250,.22);
        border-radius: 22px;
        background:
            radial-gradient(circle at 90% 15%, rgba(14,165,233,.18), transparent 30%),
            linear-gradient(120deg, rgba(19,39,69,.96), rgba(15,27,46,.96));
        box-shadow: 0 18px 55px rgba(0,0,0,.18);
        margin-bottom: 20px;
    }
    .hero h1 {
        font-size: clamp(27px, 3vw, 39px);
        margin: 0 0 10px 0;
    }
    .hero p {
        color: #b7c6d9; font-size: 14px; line-height: 1.7;
        max-width: 720px; margin: 0;
    }
    .hero-pill {
        display: inline-flex; align-items: center; gap: 7px;
        padding: 6px 11px; border-radius: 99px;
        color: #bae6fd; background: rgba(8,145,178,.15);
        border: 1px solid rgba(103,232,249,.2);
        font-size: 11px; font-weight: 700; margin-bottom: 16px;
    }
    .metric-card {
        background: linear-gradient(145deg, rgba(18,30,49,.95), rgba(13,23,39,.95));
        border: 1px solid var(--line); border-radius: 16px;
        padding: 17px 19px; min-height: 100px;
    }
    .metric-label {
        color: #94a3b8; font-size: 11px; font-weight: 700;
        text-transform: uppercase; letter-spacing: .09em;
    }
    .metric-value {
        color: #f8fafc; font: 800 25px 'Manrope', sans-serif;
        margin-top: 7px;
    }
    .section-label {
        color: #cbd5e1; font: 700 13px 'Manrope', sans-serif;
        text-transform: uppercase; letter-spacing: .1em;
        margin: 27px 0 12px;
    }
    .doc-card {
        background: rgba(16, 27, 44, .86);
        border: 1px solid var(--line); border-radius: 14px;
        padding: 15px 16px; margin-bottom: 9px;
    }
    .doc-title { color: #e2e8f0; font-size: 13px; font-weight: 700; }
    .doc-status { color: #94a3b8; font-size: 11px; margin-top: 5px; }
    .side-kicker {
        color: #64748b; font-size: 10px; font-weight: 800;
        letter-spacing: .15em; text-transform: uppercase;
        margin: 23px 0 10px;
    }
    .side-note {
        padding: 12px 13px; border-radius: 12px;
        background: rgba(30,64,175,.12);
        border: 1px solid rgba(96,165,250,.18);
        color: #a9bfd9; font-size: 11px; line-height: 1.6;
    }
    .chat-panel {
        background: rgba(13, 22, 37, .72);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 18px 20px;
    }
    [data-testid="stChatMessage"] {
        background: rgba(17, 29, 48, .72);
        border: 1px solid rgba(148,163,184,.12);
        border-radius: 16px;
        padding: 15px 17px;
        margin-bottom: 13px;
    }
    [data-testid="stChatInput"] {
        border-color: rgba(96,165,250,.32) !important;
        border-radius: 15px !important;
        background: #111d30 !important;
    }
    [data-testid="stChatInput"] textarea {
        color: #f1f5f9 !important;
    }
    .stButton > button {
        border-radius: 10px; border: 1px solid rgba(96,165,250,.25);
        background: rgba(30,64,175,.16); color: #dbeafe;
        font-weight: 700; transition: .2s ease;
    }
    .stButton > button:hover {
        border-color: #60a5fa; background: rgba(37,99,235,.28);
        color: white;
    }
    div[data-testid="stExpander"] {
        background: rgba(15, 26, 43, .65);
        border: 1px solid var(--line); border-radius: 12px;
    }
    .stAlert { border-radius: 12px; }
    hr { border-color: var(--line) !important; }
    footer { visibility: hidden; }
    @media (max-width: 800px) {
        .block-container { padding: 1.2rem 1rem 3rem; }
        .hero { padding: 23px 20px; }
        .brand-title { font-size: 21px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- RAG engine (kept intact) ----------
def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+", (text or "").lower())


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


def retrieve(question, rows, bm25, top_k=5):
    query_tokens = tokenize(question)
    scores = bm25.get_scores(query_tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [{**rows[idx], "_score": float(scores[idx])} for idx in ranked[:top_k]]


def doc_label(doc_id):
    return DOCS.get(doc_id, {}).get("title", doc_id or "Dokumen tidak diketahui")


def make_context(results):
    blocks = []
    for i, item in enumerate(results, 1):
        doc_id = item.get("document_id", "Dokumen tidak diketahui")
        article = item.get("article", "-")
        page_start = item.get("page_start", "?")
        page_end = item.get("page_end", page_start)
        blocks.append(
            f"[S{i}]\nDokumen: {doc_label(doc_id)}\n"
            f"Pasal: {article}\nHalaman PDF: {page_start}-{page_end}\n"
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


def render_sources(sources):
    for i, src in enumerate(sources, 1):
        page_start = src.get("page_start", "?")
        page_end = src.get("page_end", page_start)
        st.markdown(
            f"**[S{i}] {doc_label(src.get('document_id'))}**  \n"
            f"Pasal {src.get('article', '-')} · Halaman PDF {page_start}-{page_end}"
        )
        text = src.get("text", "")
        st.caption(text[:1400] + ("…" if len(text) > 1400 else ""))
        if i < len(sources):
            st.divider()


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
            <div class="brand-mark">📚</div>
            <div>
                <div class="brand-title" style="font-size:19px">RAG Akademik</div>
                <div class="brand-subtitle">REGULATORY INTELLIGENCE</div>
            </div>
        </div>
        <div class="side-kicker">Konfigurasi pencarian</div>
        """,
        unsafe_allow_html=True,
    )
    model = st.selectbox(
        "Model AI",
        ["llama-3.3-70b-versatile", "openai/gpt-oss-20b"],
        index=0,
    )
    top_k = st.slider("Jumlah sumber", 3, 8, 5)
    st.markdown('<div class="side-kicker">Korpus regulasi</div>', unsafe_allow_html=True)
    for d in DOCS.values():
        st.markdown(
            f"""<div class="doc-card">
                <div class="doc-title">{d['title']}</div>
                <div class="doc-status">{d['status']}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    st.markdown(
        """<div class="side-note">
        <b>Catatan keamanan</b><br>
        API key disimpan melalui Streamlit Secrets, bukan di dalam kode atau
        repository GitHub.
        </div>""",
        unsafe_allow_html=True,
    )
    st.divider()
    if st.button("＋ Percakapan baru", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption("RAG Akademik · Demo pencarian regulasi")


# ---------- Main header ----------
st.markdown(
    """
    <div class="hero">
        <div class="hero-pill">● &nbsp; ACADEMIC REGULATION ASSISTANT</div>
        <h1>Temukan dasar regulasi.<br>Jawab dengan bukti.</h1>
        <p>
            Asisten pencarian peraturan pendidikan tinggi Indonesia.
            Ajukan pertanyaan dalam bahasa sehari-hari dan telusuri jawaban
            yang disertai rujukan pasal serta halaman dokumen.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Load corpus and API key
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

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Potongan dokumen</div>'
        f'<div class="metric-value">{len(rows):,}</div></div>',
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Dokumen regulasi</div>'
        f'<div class="metric-value">{len(DOCS)}</div></div>',
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Sumber per pencarian</div>'
        f'<div class="metric-value">{top_k}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-label">Ruang konsultasi regulasi</div>', unsafe_allow_html=True)

if not api_key:
    st.warning(
        "GROQ_API_KEY belum dikonfigurasi. Tambahkan melalui "
        "Streamlit Cloud → App settings → Secrets."
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown(
        """
        <div class="chat-panel">
            <div style="font:700 16px Manrope;color:#e2e8f0;margin-bottom:7px">
                Mulai dengan pertanyaan
            </div>
            <div style="font-size:13px;color:#94a3b8;line-height:1.65">
                Tanyakan ketentuan, kewajiban perguruan tinggi, penjaminan mutu,
                atau perubahan regulasi. Jawaban akan dilengkapi sumber yang ditemukan.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**Contoh pertanyaan**")
    suggestions = [
        "Apa kewajiban perguruan tinggi dalam penjaminan mutu?",
        "Apa perubahan utama pada Permendikti Saintek Nomor 10 Tahun 2026?",
        "Bagaimana ketentuan standar nasional pendidikan tinggi?",
    ]
    suggestion_cols = st.columns(3)
    for i, suggestion in enumerate(suggestions):
        with suggestion_cols[i]:
            if st.button(suggestion, key=f"suggestion_{i}", use_container_width=True):
                st.session_state.pending_question = suggestion
                st.rerun()

# Render previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander(f"Telusuri {len(message['sources'])} sumber rujukan"):
                render_sources(message["sources"])

question = st.chat_input("Tulis pertanyaan tentang regulasi pendidikan tinggi…")
if st.session_state.get("pending_question"):
    question = st.session_state.pop("pending_question")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Menelusuri dokumen dan menyusun jawaban berbasis sumber…"):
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
        with st.expander(f"Telusuri {len(results)} sumber rujukan"):
            render_sources(results)

    st.session_state.messages.append(
        {"role": "assistant", "content": response_text, "sources": results}
    )

st.markdown(
    """
    <div style="text-align:center;color:#64748b;font-size:11px;margin-top:42px">
        RAG AKADEMIK &nbsp;·&nbsp; RETRIEVAL BERBASIS BM25 &nbsp;·&nbsp; GROQ API
        <br>Periksa kembali dokumen sumber untuk keputusan akademik dan hukum.
    </div>
    """,
    unsafe_allow_html=True,
)
