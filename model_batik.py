"""
Model klasifikasi batik: ConvNeXt-Tiny (hasil 5-fold CV, seed 42, bobot fold 4) + Grad-CAM.

Bobot disimpan sebagai ONNX presisi 16-bit yang dipecah menjadi beberapa bagian < 25 MB agar
lolos batas ukuran file GitHub. Bagian-bagian itu disatukan kembali di memori saat aplikasi mulai.
Praproses dan TTA sama dengan predict_batik.py (notebook tesis).
"""
import hashlib
import json
import os

import numpy as np
from PIL import Image

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


class ModelBatik:
    def __init__(self, folder: str = MODEL_DIR):
        import onnxruntime as ort

        with open(os.path.join(folder, "model_info.json"), encoding="utf-8") as f:
            self.info = json.load(f)
        with open(os.path.join(folder, "class_names.json"), encoding="utf-8") as f:
            self.class_names = json.load(f)

        parts = []
        for i in range(1, self.info["jumlah_bagian"] + 1):
            path = os.path.join(folder, f"convnext_tiny.onnx.part{i}")
            if not os.path.exists(path):
                raise FileNotFoundError(f"File models/{os.path.basename(path)} belum ada di repository.")
            with open(path, "rb") as f:
                parts.append(f.read())
        blob = b"".join(parts)
        if hashlib.sha256(blob).hexdigest() != self.info["sha256"]:
            raise ValueError("File bobot tidak utuh. Unggah ulang semua file convnext_tiny.onnx.part*.")

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = min(4, os.cpu_count() or 1)
        opt.enable_cpu_mem_arena = False  # hemat memori di Streamlit Cloud
        opt.enable_mem_pattern = False
        self.session = ort.InferenceSession(blob, opt, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        head = np.load(os.path.join(folder, "kepala_klasifikasi.npz"))
        self.norm_w, self.norm_b = head["norm_w"], head["norm_b"]
        self.fc_w, self.fc_b = head["fc_w"], head["fc_b"]
        if len(self.class_names) != self.fc_w.shape[0]:
            raise ValueError(
                f"class_names.json berisi {len(self.class_names)} kelas, "
                f"sedangkan model memiliki {self.fc_w.shape[0]} kelas."
            )

    # ------------------------------------------------------------------ praproses
    def praproses(self, img: Image.Image) -> np.ndarray:
        """Resize sisi pendek 320 -> 256, lalu potong tengah 224x224. Hasil uint8 (224, 224, 3)."""
        size = self.info["img_size"]
        img = img.convert("RGB")
        w, h = img.size
        s = self.info["sisi_pendek_awal"] / min(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        w, h = img.size
        short = int(round(size / self.info["resize_ratio"]))
        new = (short, int(short * h / w)) if w <= h else (int(short * w / h), short)
        img = img.resize(new, Image.BILINEAR)
        left, top = int(round((new[0] - size) / 2.0)), int(round((new[1] - size) / 2.0))
        return np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.uint8)

    # ------------------------------------------------------------------ prediksi + Grad-CAM
    def analisis(self, img: Image.Image):
        """Kembalikan (probabilitas 20 kelas, citra masukan uint8, peta fokus 7x7 dalam rentang 0-1)."""
        crop = self.praproses(img)
        x = crop.astype(np.float32) / 255.0
        x = (x - np.float32(self.info["mean"])) / np.float32(self.info["std"])
        x = x.transpose(2, 0, 1)
        # TTA: asli, balik horizontal, balik vertikal, balik keduanya
        batch = np.stack([x, x[:, :, ::-1], x[:, ::-1, :], x[:, ::-1, ::-1]]).astype(np.float32)
        fitur = np.concatenate([self.session.run(None, {self.input_name: b[None]})[0] for b in batch])  # (4, 768, 7, 7)

        v = fitur.mean((2, 3))
        mu = v.mean(1, keepdims=True)
        sd = np.sqrt(v.var(1, keepdims=True) + 1e-6)
        z = (v - mu) / sd
        logits = (z * self.norm_w + self.norm_b) @ self.fc_w.T + self.fc_b
        e = np.exp(logits - logits.max(1, keepdims=True))
        probs = (e / e.sum(1, keepdims=True)).mean(0)

        # Grad-CAM pada peta fitur terakhir untuk kelas prediksi. Kepala model hanya terdiri dari
        # rata-rata global, LayerNorm, dan satu lapisan linear, sehingga turunannya dihitung langsung.
        c = int(probs.argmax())
        u = self.fc_w[c] * self.norm_w
        bobot = (u - u.mean() - z[0] * (u * z[0]).mean()) / sd[0]
        cam = np.maximum(np.tensordot(bobot, fitur[0], axes=1), 0)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-12)
        return probs, crop, cam


def _jet(t: np.ndarray) -> np.ndarray:
    """Peta warna biru -> hijau -> kuning -> merah."""
    k = 4 * t[..., None]
    return np.clip(np.concatenate([np.minimum(k - 1.5, 4.5 - k), np.minimum(k - 0.5, 3.5 - k),
                                   np.minimum(k + 0.5, 2.5 - k)], -1), 0, 1)


def gabung_peta(crop: np.ndarray, cam: np.ndarray, alpha: float = 0.45, ukuran: int = 448):
    """Kembalikan (citra masukan, citra + peta fokus) berukuran sama."""
    dasar = Image.fromarray(crop).resize((ukuran, ukuran), Image.BICUBIC)
    peta = Image.fromarray(cam.astype(np.float32)).resize((ukuran, ukuran), Image.BILINEAR)
    b = np.asarray(dasar, dtype=np.float32) / 255
    out = (1 - alpha) * b + alpha * _jet(np.clip(np.asarray(peta), 0, 1))
    return np.asarray(dasar), (np.clip(out, 0, 1) * 255).astype(np.uint8)
