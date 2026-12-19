# Periksa Hoaks Politik

App Streamlit untuk mendeteksi hoaks politik Indonesia dari teks dan gambar. Model final: DL-B2 (IndoBERT, ResNet-18, dan skor CLIP).

## Menjalankan

    pip install -r requirements.txt
    streamlit run app.py

## Isi

| File | Isi |
|---|---|
| `app.py` | Tampilan dan empat tab: Periksa unggahan, Skor 10 model, Confusion matrix, Data uji |
| `style.css` | Warna, layout, dan animasi |
| `evaluasi.py` | Arsitektur, bobot, dan metrik dari app lama, tanpa perubahan logika |
| `inference.py` | Pemrosesan unggahan baru: OCR, IndoBERT, CNN, dan CLIP |
| `models/`, `data/` | 10 checkpoint dan fitur 502 pasangan uji dari app lama |

Bobot publik IndoBERT, CNN, EasyOCR, dan CLIP diunduh otomatis saat pemeriksaan pertama. IndoBERT dan CLIP dimuat bergantian supaya memorinya cukup untuk Streamlit Cloud.
Bingkai pemeriksa fakta dipotong manual lewat slider, karena kode potong otomatis ada di paket `IS794_UAS_v2`.
