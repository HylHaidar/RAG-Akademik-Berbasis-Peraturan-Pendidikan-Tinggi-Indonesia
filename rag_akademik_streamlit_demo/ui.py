import html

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
