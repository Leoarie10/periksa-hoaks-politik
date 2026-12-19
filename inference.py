"""Alur prediksi pasangan baru, mengikuti 02_Preprocess dan 03_Model, dengan bobot dari app lama."""
from __future__ import annotations

import ctypes
import gc
import html
import json
import re
import sys
import threading
import unicodedata

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import evaluasi

BERT_NAME = "indobenchmark/indobert-base-p1"
BERT_REVISION = "c2cd0b51ddce6580eb35263b39b0a1e5fb0a39e2"
CLIP_NAME = 'sentence-transformers/clip-ViT-B-32'
OCR_CONFIDENCE = 0.50
OCR_CANVAS = 1600
BLUR_LIMIT = 30
CLIP_AUDIT = 0.18
THRESHOLD = 0.5

# --- Pembersihan teks (02_Preprocess, bagian 2) ---
FORBIDDEN = [
    r'turn\s*back\s*hoax(?:\s*\.\s*id)?', r'ma\s*fin\s*do',
    r'hasil\s+(?:periksa|pemeriksaan|cek)\s+fakta', r'(?:cek|periksa)\s+fakta',
    r'fact\s*check(?:ing|er|ers)?', r'(?:fabricated|misleading|manipulated|imposter|impostor|false)\s+content',
    r'false\s+(?:context|connection)', r'konten\s+(?:palsu|menyesatkan|dimanipulasi)',
    r'screen\s*sho{1,2}t\s*(?:by)?', r'anti\s*hoax', r'liputan\s*6\s*(?:\.\s*com)?',
    r'kompas\s*(?:\.\s*com)?\s*(?:cek\s*fakta)?', r'www\s*\.\s*turnbackhoax\s*\.\s*id',
]
FORBIDDEN_RE = re.compile(r'(?<!\w)(?:' + '|'.join(FORBIDDEN) + r')(?!\w)', re.I)
PREFIX = re.compile(
    r'^\s*(?:\[\s*(?:salah|benar|hoaks?|hoax|palsu|klarifikasi|misinformasi)\s*\]|'
    r'(?:salah|benar|hoaks?|hoax|palsu)\s*[:\-])\s*', re.I,
)
SECTION = re.compile(r'\[\s*(?:penjelasan|kesimpulan|hasil\s+periksa\s+fakta)\s*\].*', re.I | re.S)


def normalize(value: str) -> str:
    return ' '.join(html.unescape(unicodedata.normalize('NFKC', value)).split())


def clean_text(value: str, title: bool = False) -> str:
    value = re.sub(r'</?[A-Za-z][^>]*>', ' ', normalize(value))
    if title:
        value = PREFIX.sub('', value)
    value = FORBIDDEN_RE.sub(' ', SECTION.sub('', value))
    value = re.sub(r'https?://\S+|www\.\S+', ' ', value, flags=re.I)
    value = re.sub(r'(?<!\w)@[\w.]+', ' ', value)
    return normalize(value)


# --- Gambar (02_Preprocess, bagian 1 dan citra 224 x 224) ---
def strict_rgb(source) -> Image.Image:
    with Image.open(source) as image:
        image.verify()
    source.seek(0)
    with Image.open(source) as image:
        image.load()
        if getattr(image, 'n_frames', 1) != 1:
            raise ValueError('Gambar bergerak belum didukung. Unggah JPG, PNG, atau WebP biasa.')
        image = ImageOps.exif_transpose(image)
        if 'A' in image.getbands() or 'transparency' in image.info:
            rgba = image.convert('RGBA')
            image = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba)
        return image.convert('RGB')


def sharpness(image: Image.Image) -> float:
    from scipy.ndimage import laplace

    scaled = image.copy()
    scaled.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    gray = np.asarray(scaled.convert('L'), dtype=np.int16)
    return float(laplace(gray, mode='mirror').var(dtype=np.float64))


def letterbox(image: Image.Image) -> Image.Image:
    thumb = ImageOps.contain(image, (224, 224), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (224, 224), 'white')
    canvas.paste(thumb, ((224 - thumb.width) // 2, (224 - thumb.height) // 2))
    return canvas


class Detector:
    """Encoder beku (03_Model). Head memakai checkpoint asli di folder models.

    IndoBERT dan CLIP dimuat bergantian lalu dilepas, supaya muat di memori Streamlit Cloud.
    """

    def __init__(self):
        import torch

        self.torch = torch
        self.lock = threading.Lock()
        _, _, _, self.vocab, self.nets = evaluasi.load_all()
        self.stats = json.loads((evaluasi.MODELS / 'train_only_statistics.json').read_text())
        self.cnn = {}
        self.ocr = None

    @staticmethod
    def _release():
        gc.collect()
        if sys.platform == 'linux':
            ctypes.CDLL('libc.so.6').malloc_trim(0)

    def _read_text(self, image: Image.Image) -> list:
        import easyocr

        if self.ocr is None:
            self.ocr = easyocr.Reader(['id', 'en'], gpu=False, verbose=False)
        return self.ocr.readtext(np.asarray(image), canvas_size=OCR_CANVAS)

    def _cosine(self, square: Image.Image, text: str) -> float:
        from sentence_transformers import SentenceTransformer
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        # Saat pelatihan, CLIP membaca gambar letterbox, bukan gambar asli.
        processor = CLIPImageProcessor.from_pretrained(CLIP_NAME, subfolder='0_CLIPModel')
        vision = CLIPVisionModelWithProjection.from_pretrained(
            CLIP_NAME, subfolder='0_CLIPModel', dtype=self.torch.float32).eval()
        left = vision(pixel_values=processor(images=square, return_tensors='pt')['pixel_values']).image_embeds[0].numpy()
        del vision
        self._release()
        encoder = SentenceTransformer('sentence-transformers/clip-ViT-B-32-multilingual-v1', device='cpu')
        right = encoder.encode([text], normalize_embeddings=True)[0]
        return float(np.dot(left / np.linalg.norm(left), right))

    def _encoder(self, name):
        if name not in self.cnn:
            from torchvision.models import EfficientNet_B0_Weights, ResNet18_Weights, efficientnet_b0, resnet18

            if name == 'resnet18':
                net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
                net.fc = self.torch.nn.Identity()
            else:
                net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
                net.classifier = self.torch.nn.Identity()
            self.cnn[name] = net.requires_grad_(False).eval()
        return self.cnn[name]

    def _text_features(self, main: str, ocr: str) -> np.ndarray:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(BERT_NAME, revision=BERT_REVISION)
        bert = AutoModel.from_pretrained(BERT_NAME, revision=BERT_REVISION, dtype=self.torch.float32).eval()
        batch = tokenizer([main], text_pair=[ocr], truncation='longest_first', max_length=256,
                               padding=True, return_tensors='pt')
        hidden = bert(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1).to(hidden.dtype)
        return ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).float().numpy()

    def _image_features(self, square: Image.Image, name: str) -> np.ndarray:
        from torchvision.transforms import functional as transforms

        tensor = transforms.normalize(transforms.to_tensor(square), [.485, .456, .406], [.229, .224, .225])
        return self._encoder(name)(tensor.unsqueeze(0)).float().numpy()

    def analyze(self, image: Image.Image, title: str, body: str, key: str = evaluasi.FINAL,
                on_step=lambda step: None) -> dict:
        _, encoder, mode, _, _ = evaluasi.SPEC[key]
        cnn = evaluasi.IMAGE_OF[key]
        with self.lock, self.torch.inference_mode():
            on_step(0)
            sharp = sharpness(image)
            square = letterbox(image)

            on_step(1)
            boxes = [] if sharp < BLUR_LIMIT else self._read_text(image)
            self._release()
            kept = [text for _, text, confidence in boxes if confidence >= OCR_CONFIDENCE]
            title_clean = clean_text(title, title=True)
            ocr_clean = clean_text(' '.join(kept))
            base = normalize(title_clean + '. ' + clean_text(body))
            row = pd.DataFrame([dict(title_clean=title_clean, text_clean_base=base, ocr_clean=ocr_clean)])

            on_step(2)
            bank = {f'{cnn}_cropped': self._image_features(square, cnn)}
            if encoder == 'indobert':
                bank[mode] = self._text_features(title_clean if mode == 'title_ocr' else base, ocr_clean)
                self._release()

            on_step(3)
            cosine = self._cosine(square, clean_text(title_clean + ' ' + ocr_clean))
            self._release()
            clip = np.array([[(cosine - self.stats['clip_mean']) / self.stats['clip_std']]], dtype=np.float32)

            on_step(4)
            probability = float(evaluasi.hoax_probability(key, row, bank, clip, self.vocab, self.nets[key])[0])
        return {
            'probability': probability, 'hoax': probability >= THRESHOLD, 'key': key,
            'sharpness': sharp, 'ocr_skipped': sharp < BLUR_LIMIT, 'ocr_text': ocr_clean,
            'boxes': [([[float(x), float(y)] for x, y in points], text, float(confidence))
                      for points, text, confidence in boxes],
            'cosine': cosine, 'square': square, 'image': image,
        }
