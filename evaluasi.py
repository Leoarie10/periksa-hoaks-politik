"""Model, data, dan metrik. Disalin tanpa perubahan logika dari app lama."""
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

APP = Path(__file__).resolve().parent
MODELS, DATA = APP / 'models', APP / 'data'
LABEL = {'hoax': 0, 'real': 1}
NAMA_LABEL = {0: 'hoaks', 1: 'real'}
FINAL = 'R2_title_body_OCR/DL-B2'
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

# Kunci, jenis, encoder, input teks, nama tampil
SPEC = {
    'U-T1': ('uni', 'bilstm', 'clean_ocr', 'U-T1 · BiLSTM (teks saja)', 'Unimodal'),
    'U-T2': ('uni', 'indobert', 'clean_ocr', 'U-T2 · IndoBERT (teks saja)', 'Unimodal'),
    'U-I1': ('uni', 'resnet18', None, 'U-I1 · ResNet-18 (gambar saja)', 'Unimodal'),
    'U-I2': ('uni', 'efficientnet_b0', None, 'U-I2 · EfficientNet-B0 (gambar saja)', 'Unimodal'),
    'R2_title_body_OCR/DL-B1': ('fusion', 'bilstm', 'clean_ocr', 'DL-B1 · BiLSTM + ResNet-18', 'Judul + body + OCR'),
    'R2_title_body_OCR/DL-B2': ('fusion', 'indobert', 'clean_ocr', 'DL-B2 · IndoBERT + ResNet-18 (model final)', 'Judul + body + OCR'),
    'R2_title_body_OCR/DL-B3': ('fusion', 'indobert', 'clean_ocr', 'DL-B3 · IndoBERT + EfficientNet-B0', 'Judul + body + OCR'),
    'R2_title_OCR/DL-B1': ('fusion', 'bilstm', 'title_ocr', 'DL-B1 · BiLSTM + ResNet-18', 'Judul + OCR'),
    'R2_title_OCR/DL-B2': ('fusion', 'indobert', 'title_ocr', 'DL-B2 · IndoBERT + ResNet-18', 'Judul + OCR'),
    'R2_title_OCR/DL-B3': ('fusion', 'indobert', 'title_ocr', 'DL-B3 · IndoBERT + EfficientNet-B0', 'Judul + OCR'),
}
IMAGE_OF = {'R2_title_body_OCR/DL-B1': 'resnet18', 'R2_title_body_OCR/DL-B2': 'resnet18', 'R2_title_body_OCR/DL-B3': 'efficientnet_b0',
            'R2_title_OCR/DL-B1': 'resnet18', 'R2_title_OCR/DL-B2': 'resnet18', 'R2_title_OCR/DL-B3': 'efficientnet_b0',
            'U-T1': 'resnet18', 'U-T2': 'resnet18', 'U-I1': 'resnet18', 'U-I2': 'efficientnet_b0'}
# Macro-F1 Tabel 8 naskah (dibulatkan 3 desimal), untuk pencocokan
NASKAH_F1 = {'U-T1': .895, 'U-T2': .958, 'U-I1': .922, 'U-I2': .886, 'R2_title_body_OCR/DL-B1': .911, 'R2_title_body_OCR/DL-B2': .962,
             'R2_title_body_OCR/DL-B3': .970, 'R2_title_OCR/DL-B1': .849, 'R2_title_OCR/DL-B2': .920, 'R2_title_OCR/DL-B3': .936}


# ---------------- arsitektur head (identik dengan pelatihan) ----------------
def words(value):
    return re.findall(r'\w+|[^\w\s]', str(value).casefold())


def sequence(base, ocr, max_tokens=256):
    primary, secondary = words(base), words(ocr)
    reserved = min(len(secondary), 96, max_tokens)
    return primary[:max_tokens - reserved] + secondary[:reserved] or ['<UNK>']


def text_rows(frame, mode):
    base = frame.title_clean if mode == 'title_ocr' else frame.text_clean_base
    return [sequence(b, o) for b, o in zip(base, frame.ocr_clean)]


class Bilstm(nn.Module):
    def __init__(self, size, cfg):
        super().__init__()
        self.embedding = nn.Embedding(size, cfg['embedding_dim'], padding_idx=0)
        self.lstm = nn.LSTM(cfg['embedding_dim'], cfg['lstm_hidden'], batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(cfg['dropout']); self.output_dim = 2 * cfg['lstm_hidden']

    def forward(self, ids, lengths):
        packed = pack_padded_sequence(self.embedding(ids), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.dropout(torch.cat([hidden[-2], hidden[-1]], 1))


class Fusion(nn.Module):
    def __init__(self, image_dim, cfg, vocab_size=None):
        super().__init__()
        self.bilstm = Bilstm(vocab_size, cfg) if vocab_size is not None else None
        text_dim = self.bilstm.output_dim if self.bilstm is not None else 768
        h, d = cfg['head_hidden'], cfg['dropout']
        self.text_projection = nn.Sequential(nn.Linear(text_dim, h), nn.LayerNorm(h), nn.ReLU())
        self.image_projection = nn.Sequential(nn.Linear(image_dim, h), nn.LayerNorm(h), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(d), nn.Linear(2 * h + 1, h), nn.ReLU(), nn.Dropout(d), nn.Linear(h, 2))

    def forward(self, image, clip, ids=None, lengths=None, text=None):
        feature = self.bilstm(ids, lengths) if self.bilstm is not None else text
        return self.head(torch.cat([self.text_projection(feature), self.image_projection(image), clip], 1))


class Unimodal(nn.Module):
    def __init__(self, encoder, dimension, cfg, vocab_size=None):
        super().__init__()
        self.encoder = encoder
        self.bilstm = Bilstm(vocab_size, cfg) if encoder == 'bilstm' else None
        h = cfg['head_hidden']
        self.projection = nn.Sequential(nn.Linear(self.bilstm.output_dim if self.bilstm else dimension, h), nn.LayerNorm(h), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(cfg['dropout']), nn.Linear(h, h), nn.ReLU(), nn.Dropout(cfg['dropout']), nn.Linear(h, 2))

    def forward(self, image, clip, ids=None, lengths=None, text=None):
        feature = self.bilstm(ids, lengths) if self.encoder == 'bilstm' else (text if self.encoder == 'indobert' else image)
        return self.head(self.projection(feature))


# ---------------- data & inferensi ----------------
def read_csv(path):
    return pd.read_csv(path, dtype={'id': str}, keep_default_na=False)


@st.cache_resource(show_spinner=False)
def load_all():
    rec = read_csv(DATA / 'deploy_records.csv')
    z = np.load(DATA / 'deploy_fitur.npz')
    assert z['ids'].tolist() == rec.id.tolist()
    bank = {k: z[k].astype(np.float32) for k in z.files if k != 'ids'}
    stats = json.loads((MODELS / 'train_only_statistics.json').read_text())
    clip = ((rec.clip_cosine.astype(np.float32) - stats['clip_mean']) / stats['clip_std']).to_numpy().reshape(-1, 1)
    cfg = json.loads((MODELS / FINAL / 'contract.json').read_text())['configuration']
    vocab = {v: json.loads((MODELS / v / 'vocabulary.json').read_text(encoding='utf-8')) for v in ['R2_title_body_OCR', 'R2_title_OCR']}
    nets = {}
    for key, (kind, enc, mode, _, _) in SPEC.items():
        dim = bank[f'{IMAGE_OF[key]}_cropped'].shape[1]
        if kind == 'fusion':
            v = key.split('/')[0]
            net = Fusion(dim, cfg, len(vocab[v]) if enc == 'bilstm' else None); path = MODELS / key / 'best.pt'
        else:
            net = Unimodal(enc if enc != 'resnet18' and enc != 'efficientnet_b0' else 'image', dim if enc in ('resnet18', 'efficientnet_b0') else 768,
                           cfg, len(vocab['R2_title_body_OCR']) if enc == 'bilstm' else None); path = MODELS / 'unimodal' / key / 'best.pt'
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)); nets[key] = net.eval()
    return rec, bank, clip, vocab, nets


@torch.inference_mode()
def hoax_probability(key, rec, bank, clip, vocab, net, rows=None):
    kind, enc, mode, _, _ = SPEC[key]
    idx = np.arange(len(rec)) if rows is None else np.asarray(rows)
    tokens = None
    if enc == 'bilstm':
        voc = vocab[key.split('/')[0]] if kind == 'fusion' else vocab['R2_title_body_OCR']
        tokens = [[voc.get(w, 1) for w in row] for row in text_rows(rec.iloc[idx], mode)]
    image = torch.from_numpy(bank[f'{IMAGE_OF[key]}_cropped'][idx])
    text = torch.from_numpy(bank[mode][idx]) if (enc == 'indobert') else None
    cl = torch.from_numpy(clip[idx])
    out = []
    for s in range(0, len(idx), 64):
        sl = slice(s, s + 64); ids = lengths = None
        if tokens is not None:
            rows_ = [torch.tensor(t, dtype=torch.long) for t in tokens[sl]]
            ids, lengths = pad_sequence(rows_, batch_first=True), torch.tensor([len(t) for t in rows_])
        logits = net(image[sl], cl[sl], ids, lengths, None if text is None else text[sl])
        out.append(torch.softmax(logits, 1)[:, 0].numpy())
    return np.concatenate(out)


def macro_f1(y, p):
    s = []
    for c in (0, 1):
        tp = np.sum((p == c) & (y == c)); d = 2 * tp + np.sum((p == c) & (y != c)) + np.sum((p != c) & (y == c))
        s.append(0.0 if d == 0 else 2 * tp / d)
    return float(np.mean(s))


def bootstrap_ci(y, p, reps=5000, seed=42):
    rng = np.random.default_rng(seed); n = len(y)
    return np.percentile([macro_f1(y[i], p[i]) for i in (rng.integers(0, n, n) for _ in range(reps))], [2.5, 97.5]).tolist()


def mcnemar_p(y, a, b):
    ra, rb = a == y, b == y; x, z = int((ra & ~rb).sum()), int((~ra & rb).sum())
    return 1.0 if x + z == 0 else float(binomtest(x, x + z, .5).pvalue)


@st.cache_data(show_spinner=False)
def evaluasi():
    rec, bank, clip, vocab, nets = load_all()
    prob = {k: hoax_probability(k, rec, bank, clip, vocab, nets[k]) for k in SPEC}
    pred = {k: np.where(p >= .5, 0, 1) for k, p in prob.items()}
    elig = rec.metric_eligible.astype(str).eq('True').to_numpy()
    y = rec.label.map(LABEL).to_numpy()
    # pencocokan dengan arsip prediksi saat eksperimen
    arsip = read_csv(DATA / 'arsip_prediksi_deploy.csv'); arsip = arsip[arsip.metric_eligible.astype(str).eq('True')]
    cocok = {}
    for k in SPEC:
        if k.startswith('U-'):
            a = read_csv(MODELS / 'unimodal' / k / 'deploy_predictions.csv'); pa = a.prediction_id.astype(int).to_numpy()
        else:
            a = arsip[arsip.checkpoint.eq(k)]; pa = a.prediction.map(LABEL).to_numpy()
        cocok[k] = bool((a.id.to_numpy() == rec.id[elig].to_numpy()).all() and (pa == pred[k][elig]).all())
    ye, fin = y[elig], pred[FINAL][elig]
    rows = []
    for k, (_, _, _, nama, grup) in SPEC.items():
        p = pred[k][elig]; lo, hi = bootstrap_ci(ye, p); cm = confusion_matrix(ye, p, labels=[0, 1])
        rows.append({'Input': grup, 'Model': nama, 'key': k, 'Macro-F1': macro_f1(ye, p), 'CI 2,5%': lo, 'CI 97,5%': hi,
                     'Recall hoaks': cm[0, 0] / cm[0].sum(), 'Recall real': cm[1, 1] / cm[1].sum(),
                     'Hoaks terlewat': int(cm[0, 1]), 'Alarm palsu': int(cm[1, 0]),
                     'McNemar p vs final': np.nan if k == FINAL else mcnemar_p(ye, p, fin),
                     'Naskah': NASKAH_F1[k], 'Sama dgn arsip': cocok[k]})
    return pd.DataFrame(rows), prob, pred, elig, y
