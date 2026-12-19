"""Periksa Hoaks Politik: pemeriksaan unggahan baru dan evaluasi 10 model."""
from __future__ import annotations

import base64
import html
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import ImageDraw
from sklearn.metrics import confusion_matrix

import evaluasi
import inference
from evaluasi import DATA, FINAL, MODELS, SPEC

st.set_page_config(page_title='Periksa Hoaks Politik', page_icon='🔎', layout='wide',
                   initial_sidebar_state='collapsed')

STEPS = ['Menyiapkan gambar', 'Membaca tulisan di gambar', 'Memahami teks dan gambar',
         'Mencocokkan teks dengan gambar', 'Menghitung skor']


@st.cache_resource(show_spinner=False)
def load_detector():
    return inference.Detector()


def show(target, markup):
    # st.html menyaring SVG dan @property, jadi dipakai markdown tanpa baris kosong.
    target.markdown(' '.join(line.strip() for line in markup.splitlines() if line.strip()), unsafe_allow_html=True)


def data_uri(image, side=900):
    copy = image.copy()
    copy.thumbnail((side, side))
    buffer = BytesIO()
    copy.save(buffer, 'JPEG', quality=86)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()


def percent(value):
    return f'{value * 100:.1f}'.replace('.', ',')


def dial(angle=0, idle=False):
    return f'''<svg class="dial {'siaga' if idle else ''}" viewBox="0 0 320 196" aria-hidden="true" style="--sudut:{angle:.1f}deg">
<defs><linearGradient id="nada" x1="0" x2="1"><stop offset="0" stop-color="#5fd3a6"/><stop offset=".5" stop-color="#f2a541"/><stop offset="1" stop-color="#ff5a3c"/></linearGradient></defs>
<path class="busur" pathLength="100" d="M40 160 A120 120 0 0 1 280 160" stroke="url(#nada)"/>
<path d="M160 22 V62" stroke="#fbf1e0" stroke-width="2"/>
<g class="jarum"><path d="M155 160 L160 62 L165 160 Z" fill="#fbf1e0"/><circle cx="160" cy="160" r="11" fill="#fbf1e0"/></g>
<text x="40" y="192" text-anchor="middle">Real</text><text x="280" y="192" text-anchor="middle">Hoaks</text></svg>'''


def empty_panel():
    return f'''<div class="hasil kosong">{dial(idle=True)}<h2>Hasil muncul di sini</h2>
<p>Unggah gambar unggahan, salin judul dan isinya, lalu tekan Periksa.</p></div>'''


def progress_panel(uri, current):
    rows = ''.join(f'<li class="{"selesai" if i < current else "jalan" if i == current else ""}">{name}</li>'
                   for i, name in enumerate(STEPS))
    return f'<div class="hasil"><div class="pindai"><img src="{uri}" alt=""></div><ol class="langkah">{rows}</ol><p class="muat">Biasanya sekitar 20 detik. Pemeriksaan pertama lebih lama karena model diunduh dulu.</p></div>'


def message_panel(title, text):
    return f'<div class="hasil kosong" role="alert"><h2>{html.escape(title)}</h2><p>{html.escape(text)}</p></div>'


def result_panel(result):
    probability, hoax = result['probability'], result['hoax']
    title = 'Terindikasi hoaks' if hoax else 'Tidak terindikasi hoaks'
    note = ('Dahulukan unggahan ini untuk diperiksa. Cari sumber aslinya sebelum dibagikan.' if hoax else
            'Polanya lebih mirip berita asli. Ini bukan bukti bahwa isinya benar.')
    if result['ocr_skipped']:
        ocr = 'Dilewati karena gambar terlalu buram.'
    elif result['ocr_text']:
        text = result['ocr_text']
        ocr = html.escape(text[:220] + ('…' if len(text) > 220 else ''))
    else:
        ocr = 'Tidak ada tulisan yang terbaca jelas.'
    clip = f"{result['cosine']:.3f}".replace('.', ',')
    clip_note = 'rendah, gambar dan teks mungkin tidak berkaitan' if result['cosine'] < inference.CLIP_AUDIT else 'dalam rentang wajar'
    sharp = f"{result['sharpness']:,.0f}".replace(',', '.')
    whole, decimal = percent(probability).split(',')
    return f'''<div class="hasil" role="status">{dial(-90 + 180 * probability)}
<div class="skor" style="--nilai:{whole};--nada:var(--{'hoax' if hoax else 'real'})" aria-label="Skor hoaks {whole},{decimal} persen"><small>,{decimal}%</small></div>
<div class="vonis"><h2>{title}</h2><p>{note}</p></div>
<ul class="bukti"><li style="--i:0"><b>Tulisan di gambar</b><span>{ocr}</span></li>
<li style="--i:1"><b>Kecocokan CLIP</b><span>{clip}, {clip_note}</span></li>
<li style="--i:2"><b>Ketajaman gambar</b><span>{sharp} (OCR dilewati di bawah {inference.BLUR_LIMIT})</span></li></ul></div>'''


def trace_section(result):
    marked = result['image'].copy()
    draw = ImageDraw.Draw(marked)
    width = max(2, marked.width // 220)
    for points, _, confidence in result['boxes']:
        color = '#5fd3a6' if confidence >= inference.OCR_CONFIDENCE else '#ff6b4a'
        draw.line([tuple(p) for p in points] + [tuple(points[0])], fill=color, width=width)
    kept = sum(confidence >= inference.OCR_CONFIDENCE for *_, confidence in result['boxes'])
    figures = [(result['image'], 'Gambar yang diperiksa.'),
               (marked, f"{kept} dari {len(result['boxes'])} kotak tulisan dipakai. Hijau dipakai, oranye kurang yakin."),
               (result['square'], 'Ukuran 224 × 224 piksel yang dibaca ResNet-18.')]
    body = ''.join(f'<figure style="--i:{i}"><img src="{data_uri(image)}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'
                   for i, (image, caption) in enumerate(figures))
    return f'<section class="bagian"><h2>Yang dilihat model</h2><div class="jejak">{body}</div></section>'


def flow_section():
    def box(x, y, w, title, sub, fill):
        return (f'<rect x="{x}" y="{y}" width="{w}" height="66" rx="13" fill="{fill}"/>'
                f'<text x="{x + 18}" y="{y + 28}">{title}</text><text class="kecil" x="{x + 18}" y="{y + 49}">{sub}</text>')

    paths = ['M210 53 H300', 'M210 173 C255 173 255 53 300 53', 'M210 173 H300', 'M210 173 C255 173 255 293 300 293',
             'M210 53 C255 53 255 173 300 173', 'M560 53 C620 53 600 173 660 173', 'M560 173 H660',
             'M560 293 C620 293 600 173 660 173', 'M860 173 H930']
    lines = ''.join(f'<path d="{d}"/><path class="arus" style="--i:{i}" d="{d}"/>' for i, d in enumerate(paths))
    return f'''<section class="bagian"><h2>Cara model menilai</h2>
<p>Model DL-B2 membaca teks dan gambar secara terpisah, mengukur kecocokan keduanya, lalu menggabungkannya menjadi satu skor.</p>
<div class="gulir"><svg class="alur" viewBox="0 0 1100 346" role="img" aria-label="Teks dan gambar diproses IndoBERT, CLIP, dan ResNet-18, lalu digabung menjadi skor hoaks">
{lines}{box(10, 20, 200, 'Judul dan isi', 'Teks dibersihkan', '#5a2440')}{box(10, 140, 200, 'Gambar', 'Tulisan dibaca EasyOCR', '#5a2440')}
{box(300, 20, 260, 'IndoBERT', 'Judul, isi, dan tulisan gambar', '#17494b')}{box(300, 140, 260, 'CLIP', 'Kecocokan judul dan gambar', '#17494b')}
{box(300, 260, 260, 'ResNet-18', 'Ciri visual gambar', '#17494b')}{box(660, 140, 200, 'Penggabungan', 'Jaringan MLP', '#8f3a1c')}
{box(930, 140, 160, 'Skor hoaks', 'Batas 50%', '#8a5a14')}</svg></div></section>'''


def score_section():
    return '''<section class="bagian"><h2>Seberapa bisa diandalkan</h2><div class="ukuran">
<div><strong>0,974</strong><p>Macro-F1 di jurnal pada 421 data uji. Data yang saling berkaitan tidak dipisah ke data latih dan data uji.</p></div>
<div><strong>0,962</strong><p>Macro-F1 di jurnal pada 241 pasangan teks dan gambar dari data deployment yang lolos audit.</p></div></div>
<div class="batas"><b>Skor ini alat bantu, bukan putusan.</b> Tanpa isi berita, macro-F1 turun menjadi 0,928. Pada kelompok berita yang tidak pernah dilihat saat pelatihan, nilainya 0,903. Keputusan akhir tetap pada pemeriksa fakta.</div></section>'''


def short(key):
    return SPEC[key][3].split(' · ')[0]


def full_name(key):
    return f'{SPEC[key][3]}, {SPEC[key][4]}' if '/' in key else SPEC[key][3]


def number(value, digits=3):
    return f'{value:.{digits}f}'.replace('.', ',')


def score_chart(table, selected):
    """Titik macro-F1 dengan rentang CI 95% pada sumbu 0,75 sampai 1."""
    spot = lambda value: (value - .75) / .25 * 100
    rows = ''
    for i, row in enumerate(table.to_dict('records')):
        low, high = spot(row['CI 2,5%']), spot(row['CI 97,5%'])
        rows += f'''<li class="{'pilih' if row['key'] == selected else ''}" style="--i:{i}"><span class="nama"><b>{short(row['key'])}</b> {row['Input'] if '/' in row['key'] else row['Model'].split(' · ')[1]}</span>
<span class="rel"><i style="left:{low:.1f}%;width:{high - low:.1f}%"></i><em style="left:{spot(row['Macro-F1']):.1f}%"></em></span>
<span class="nilai">{number(row['Macro-F1'])}</span></li>'''
    return f'''<ul class="peringkat">{rows}</ul><div class="sumbu"><span>0,75</span><span>0,80</span><span>0,85</span><span>0,90</span><span>0,95</span><span>1</span></div>'''


def matrix(cm, title, small=False):
    cells = ''
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        share = cm[i, j] / cm[i].sum()
        detail = '' if small else f'<small>{percent(share)}%</small>'
        cells += f'<td class="{"benar" if i == j else "salah"}" style="--p:{share * 100:.0f}%"><b>{cm[i, j]}</b>{detail}</td>' + ('</tr><tr><th scope="row">Real</th>' if (i, j) == (0, 1) else '')
    return f'''<table class="matriks {'kecil' if small else ''}"><caption>{title}</caption><thead><tr><td></td><th scope="col">Diduga hoaks</th><th scope="col">Diduga real</th></tr></thead>
<tbody><tr><th scope="row">Hoaks</th>{cells}</tr></tbody></table>'''


show(st, f"<style>{(Path(__file__).parent / 'style.css').read_text(encoding='utf-8')}</style>")
words = ''.join(f'<span style="--i:{i}">{word}</span> ' for i, word in enumerate('Periksa dulu sebelum dibagikan.'.split()))
show(st, f'''<header class="hero"><h1>{words}</h1>
<p>Unggah gambar dan teks dari unggahan politik. Model membaca keduanya dan memberi skor kemungkinan hoaks.</p></header>''')

tab_check, tab_scores, tab_matrix, tab_pairs = st.tabs(
    ['Periksa unggahan', 'Skor 10 model', 'Confusion matrix', 'Data uji'])

with tab_check:
    form, output = st.columns([1, 1], gap='large')
    with form, st.container(key='kertas'):
        upload = st.file_uploader('Gambar unggahan', type=['jpg', 'jpeg', 'png', 'webp'])
        image = None
        if upload:
            try:
                image = inference.strict_rgb(upload)
            except Exception as error:
                st.error(str(error) if isinstance(error, ValueError) else 'Gambar tidak bisa dibaca. Coba simpan ulang sebagai JPG atau PNG.')
        if image is not None:
            with st.expander('Potong bingkai di sekitar gambar'):
                st.caption('Pakai kalau gambar berada di dalam bingkai situs pemeriksa fakta.')
                left, right = st.slider('Kiri dan kanan (%)', 0, 100, (0, 100))
                top, bottom = st.slider('Atas dan bawah (%)', 0, 100, (0, 100))
            if right - left >= 5 and bottom - top >= 5:
                w, h = image.size
                image = image.crop((w * left // 100, h * top // 100, w * right // 100, h * bottom // 100))
            else:
                st.warning('Area potong terlalu kecil, jadi gambar utuh yang dipakai.')
            st.image(image, width="stretch")
        title = st.text_input('Judul', placeholder='Contoh: Presiden resmikan jalan tol baru di Sumatra')
        body = st.text_area('Isi unggahan (opsional)', height=150, placeholder='Tempel isi berita atau caption di sini')
        with st.expander('Ganti model'):
            model = st.selectbox('Model', [k for k in SPEC if '/' in k], index=[k for k in SPEC if '/' in k].index(FINAL), format_func=full_name, key='model_baru')
        submitted = st.button('Periksa', type='primary', width='stretch')

    with output:
        panel = st.empty()

    inputs = (upload.file_id if upload else None, image.size if image else None, title, body, model)
    if submitted:
        st.session_state.pop('result', None)
        if image is None:
            show(panel, message_panel('Gambarnya belum ada', 'Unggah gambar dari unggahan yang mau diperiksa.'))
        elif not title.strip():
            show(panel, message_panel('Judulnya belum diisi', 'Tulis judul atau kalimat pertama dari unggahan itu.'))
        else:
            uri = data_uri(image)
            show(panel, progress_panel(uri, 0))
            try:
                detector = load_detector()
                result = detector.analyze(image, title, body, model, lambda step: show(panel, progress_panel(uri, step)))
                st.session_state.result = (inputs, result)
            except Exception as error:
                print('Pemeriksaan gagal:', repr(error))
                show(panel, message_panel('Pemeriksaan gagal', 'Model tidak bisa memproses unggahan ini. Coba lagi atau pakai gambar lain.'))
    elif 'result' not in st.session_state:
        show(panel, empty_panel())

    if 'result' in st.session_state:
        saved, result = st.session_state.result
        if saved == inputs:
            show(panel, result_panel(result))
            show(st, trace_section(result))
        else:
            show(panel, message_panel('Isinya berubah', 'Tekan Periksa untuk menilai versi yang baru.'))

    show(st, flow_section())
    show(st, score_section())

with tab_scores:
    loading = st.empty()
    show(loading, '<p class="muat">Menilai 10 model pada data uji…</p>')
    table, PROB, PRED, ELIG, Y = evaluasi.evaluasi()
    REC = evaluasi.load_all()[0]
    loading.empty()
    show(st, '''<section class="bagian rapat"><h2>DL-B2 dibanding model lain</h2>
<p>Titik adalah macro-F1 pada 241 pasangan yang lolos audit. Garis adalah rentang kepercayaan 95%. Semua dihitung langsung dari bobot model di app ini.</p></section>''')
    with st.container(key='kertas_skor'):
        chosen = st.selectbox('Model yang disorot', list(SPEC), index=list(SPEC).index(FINAL), format_func=full_name, key='model_skor')
    row = table.set_index('key').loc[chosen]
    show(st, f'''<div class="angka"><div><strong>{number(row['Macro-F1'])}</strong><span>Macro-F1</span></div><div><strong>{number(row['Recall hoaks'])}</strong><span>Recall hoaks</span></div>
<div><strong>{number(row['Recall real'])}</strong><span>Recall real</span></div><div><strong>{row['Hoaks terlewat']}</strong><span>Hoaks terlewat</span></div><div><strong>{row['Alarm palsu']}</strong><span>Alarm palsu</span></div></div>''')
    show(st, score_chart(table, chosen))
    with st.container(key='kertas_tabel'):
        view = table.drop(columns='key').copy()
        view['Macro-F1 (95% CI)'] = [f'{a:.3f} ({b:.3f}–{c:.3f})' for a, b, c in zip(table['Macro-F1'], table['CI 2,5%'], table['CI 97,5%'])]
        view['McNemar p vs final'] = ['–' if np.isnan(p) else '< 0.001' if p < .001 else f'{p:.3f}' for p in table['McNemar p vs final']]
        view = view[['Input', 'Model', 'Macro-F1 (95% CI)', 'Recall hoaks', 'Recall real', 'Hoaks terlewat', 'Alarm palsu',
                     'McNemar p vs final', 'Naskah', 'Sama dgn arsip']]
        st.dataframe(view.style.format({'Recall hoaks': '{:.3f}', 'Recall real': '{:.3f}', 'Naskah': '{:.3f}'})
                     .apply(lambda r: ['background-color: #f6cf9a; font-weight: 600' if 'final' in r['Model'] else '' for _ in r], axis=1),
                     hide_index=True, width='stretch')
        same = all(abs(round(a, 3) - b) < 5e-4 for a, b in zip(table['Macro-F1'], table['Naskah']))
        st.caption(f"Macro-F1 {'sama dengan' if same else 'BERBEDA dari'} naskah. Prediksi {'identik' if table['Sama dgn arsip'].all() else 'TIDAK identik'} dengan arsip eksperimen. "
                   'Rentang memakai 5.000 resample bootstrap (seed 42). McNemar eksak membandingkan tiap model dengan DL-B2 final.')
        st.download_button('Unduh tabel (CSV)', table.drop(columns='key').to_csv(index=False), 'tabel8_deploy.csv', 'text/csv')

with tab_matrix:
    show(st, '''<section class="bagian rapat"><h2>Di mana model salah</h2>
<p>Baris adalah label sebenarnya, kolom adalah dugaan model. Hoaks yang terlewat lebih merugikan daripada alarm palsu karena klaim palsu lolos tanpa ditinjau.</p></section>''')
    with st.container(key='kertas_matriks'):
        shown = st.selectbox('Model', list(SPEC), index=list(SPEC).index(FINAL), format_func=full_name, key='model_matriks')
    deploy_cm = confusion_matrix(Y[ELIG], PRED[shown][ELIG], labels=[0, 1])
    test = evaluasi.read_csv(MODELS / ('unimodal/' + shown if shown.startswith('U-') else shown) / 'test_predictions.csv')
    test_cm = confusion_matrix(test.label_id.astype(int), test.prediction_id.astype(int), labels=[0, 1])
    show(st, f'<div class="dua">{matrix(deploy_cm, "Data deployment, 241 pasangan")}{matrix(test_cm, "Data uji, 421 pasangan")}</div>')
    matrices = {k: confusion_matrix(Y[ELIG], PRED[k][ELIG], labels=[0, 1]) for k in SPEC}
    grid = ''.join(matrix(cm, f"{short(k)}<br><small>{SPEC[k][4] if '/' in k else SPEC[k][3].split(' · ')[1]}</small>", small=True) for k, cm in matrices.items())
    show(st, f'<section class="bagian"><h2>Semua model pada data deployment</h2><div class="petak">{grid}</div></section>')
    with st.container(key='polos_unduh'):
        st.download_button('Unduh confusion matrix (CSV)', pd.DataFrame([
            dict(model=SPEC[k][3], input=SPEC[k][4], **dict(zip(['hoaks→hoaks', 'hoaks→real', 'real→hoaks', 'real→real'], cm.ravel().tolist())))
            for k, cm in matrices.items()]).to_csv(index=False), 'confusion_matrix_deploy.csv', 'text/csv')

with tab_pairs:
    show(st, '''<section class="bagian rapat"><h2>Telusuri data uji</h2>
<p>Ada 502 pasangan berlabel, dan 241 di antaranya lolos audit. Pilih satu untuk melihat teksnya dan skor dari semua model.</p></section>''')
    with st.container(key='kertas_pasangan'):
        key = st.selectbox('Model', list(SPEC), index=list(SPEC).index(FINAL), format_func=full_name, key='model_pasangan')
        left, right = st.columns(2)
        scope = left.radio('Data', ['Lolos audit (241)', 'Semua (502)'], horizontal=True)
        outcome = right.radio('Hasil', ['Semua', 'Salah prediksi', 'Benar'], horizontal=True)
        pairs = REC[['id', 'title', 'label', 'metric_eligible']].copy()
        pairs['prob_hoaks'] = PROB[key]
        pairs['prediksi'] = np.where(PRED[key] == 0, 'hoax', 'real')
        pairs['benar'] = pairs.prediksi.eq(pairs.label)
        if scope.startswith('Lolos'):
            pairs = pairs[ELIG]
        if outcome != 'Semua':
            pairs = pairs[pairs.benar if outcome == 'Benar' else ~pairs.benar]
        st.dataframe(pairs.style.format({'prob_hoaks': '{:.3f}'}), hide_index=True, width='stretch', height=260)
        records = REC.set_index('id')
        if len(pairs):
            pid = st.selectbox('Lihat pasangan', pairs.id.tolist(), format_func=lambda i: f"{i} · {records.loc[i, 'title'][:90]}")
        else:
            pid = None
            st.info('Tidak ada pasangan untuk pilihan ini.')
    if pid:
        record, index = records.loc[pid], int(np.flatnonzero(REC.id.eq(pid))[0])
        if (DATA / record.image_path).is_file():
            st.image(str(DATA / record.image_path), width=420)
        cut = lambda text, size: html.escape(text[:size] + ('…' if len(text) > size else ''))
        bars = ''.join(f'''<li style="--i:{i}"><span class="nama"><b>{short(k)}</b> {SPEC[k][4] if '/' in k else SPEC[k][3].split(' · ')[1]}</span>
<span class="batang {'h' if PRED[k][index] == 0 else 'r'}"><i style="width:{max(PROB[k][index] * 100, .6):.1f}%"></i></span><span class="nilai">{percent(PROB[k][index])}%</span></li>''' for i, k in enumerate(SPEC))
        texts = f'<p>{cut(record.body, 600)}</p>' if record.body.strip() else '<p>Pasangan ini tidak punya isi berita.</p>'
        if record.ocr_clean.strip():
            texts += f'<p><b>Tulisan di gambar:</b> {cut(record.ocr_clean, 300)}</p>'
        show(st, f'''<div class="dua atas"><div class="kutipan"><h3>{html.escape(record.title)}</h3><p><b>Label sebenarnya:</b> {'hoaks' if record.label == 'hoax' else 'real'}</p>{texts}</div>
<div><h3 class="sub">Skor hoaks dari tiap model</h3><ul class="peringkat">{bars}</ul></div></div>''')
