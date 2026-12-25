# RAG Akademik — Streamlit Demo

Aplikasi demonstrasi RAG untuk pencarian peraturan pendidikan tinggi Indonesia.

## Catatan metodologis
Versi ini menggunakan BM25 pada `current_article_chunks.jsonl` dan Groq API untuk generasi jawaban. Ini adalah **demo deployment**, bukan reproduksi penuh pipeline eksperimen yang menggunakan BM25 + BGE-M3 + RRF + BGE Reranker + Qwen2.5-7B-Instruct.

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

Atur environment variable `GROQ_API_KEY` sebelum menjalankan, atau gunakan Streamlit Secrets saat deploy.

## Deploy ke Streamlit Community Cloud
1. Buat repository GitHub baru.
2. Upload `app.py`, `requirements.txt`, dan folder `data/`.
3. Di Streamlit Community Cloud, pilih repository, branch `main`, dan file `app.py`.
4. Setelah aplikasi dibuat, buka App settings → Secrets.
5. Tambahkan:
```toml
GROQ_API_KEY = "isi_api_key_groq_di_sini"
```
6. Simpan secrets dan restart/redeploy aplikasi.

Jangan pernah mengunggah API key ke GitHub atau membagikannya di chat.

## Dokumen dalam korpus
- Permendikbudristek Nomor 53 Tahun 2023 (historis/digantikan)
- Permendikti Saintek Nomor 39 Tahun 2025 (peraturan dasar)
- Permendikti Saintek Nomor 10 Tahun 2026 (perubahan atas 39/2025)

## Batasan
- Retrieval demo ini lexical BM25, bukan dense BGE-M3 atau hybrid RRF.
- Tidak ada reranker pada versi demo ini.
- Model jawaban menggunakan Groq API, bukan Qwen2.5-7B-Instruct.
- Status hukum harus diperiksa pada sumber resmi sebelum digunakan sebagai dasar keputusan.
