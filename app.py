"""
Dashboard Klasifikasi Motif Batik Indonesia
CNN (ConvNeXt-Tiny, transfer learning) + Explainable AI (Grad-CAM)

Penelitian tesis Magister Sistem Informasi
Sekolah Pascasarjana, Universitas Diponegoro
Peneliti: Munasyifa Alfiah (NIM 30000325410018)

Menjalankan:  streamlit run app.py
Isi berkas :  app.py (halaman) · model_batik.py (prediksi, Grad-CAM) · grafik.py (grafik)
              tampilan.py + assets/gaya.css (tampilan) · data/ (angka hasil) · models/ (bobot)
"""
import html
import json
import os
import re

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import grafik
import tampilan as tp
from grafik import koma
from model_batik import ModelBatik, gabung_peta

try:
    from st_keyup import st_keyup  # paket: streamlit-keyup
except ImportError:
    st_keyup = None

os.chdir(os.path.dirname(os.path.abspath(__file__)))

RESEARCHER = "Munasyifa Alfiah"
NIM = "30000325410018"
PROGRAM = "Magister Sistem Informasi"
FACULTY = "Sekolah Pascasarjana"
UNIVERSITY = "Universitas Diponegoro"
THESIS_TITLE = "Klasifikasi Motif Batik Indonesia Menggunakan Metode Convolutional Neural Network dan Explainable Artificial Intelligence"
UTAMA = "ConvNeXt-Tiny"
AMBANG = 0.70  # ambang confidence, sesuai Subbab 3.2.10 tesis
RESULT_DIR = os.path.join("assets", "hasil")

st.set_page_config(
    page_title="Klasifikasi Motif Batik | Universitas Diponegoro",
    page_icon=tp.make_favicon(),
    layout="wide",
    initial_sidebar_state="auto",
)
st.markdown(tp.css(), unsafe_allow_html=True)


# ----------------------------------------------------------------------
# UTILITAS
# ----------------------------------------------------------------------
def esc(text) -> str:
    return html.escape(str(text))


def tulis(teks: str):
    for kata in ("ConvNeXt-Tiny", "Grad-CAM", "F1-score"):  # tidak terpotong di akhir baris
        teks = teks.replace(kata, f'<span class="nb">{kata}</span>')
    st.markdown(teks, unsafe_allow_html=True)


def pct(prob: float, digits: int = 2) -> str:
    return koma(prob * 100, digits) + "%"


def nama_motif(slug: str) -> str:
    """'batik_bokor_kencono' -> 'Batik Bokor Kencono'."""
    return "Batik " + tp.norm_key(slug).replace("-", " ").title()


def judul(title: str, sub: str = ""):
    s = f'<div class="sec-sub">{sub}</div>' if sub else ""
    tulis(f'<div class="sec"><div class="sec-title">{esc(title)}</div>{s}</div>')


def subjudul(title: str, teks: str = ""):
    t = f'<div class="lead">{teks}</div>' if teks else ""
    tulis(f'<div class="subhead">{esc(title)}</div>{t}')


def angka(items, kolom=4):
    """Kartu angka: (angka, label, keterangan, ditonjolkan)."""
    isi = "".join(
        f'<div class="box{" hi" if hi else ""}"><div class="num">{n}</div><div class="num-l">{l}</div><div class="num-s">{s}</div></div>'
        for n, l, s, hi in items
    )
    tulis(f'<div class="grid{kolom}">{isi}</div>')


def langkah(items, kolom, nomor=True):
    isi = "".join(
        f'<div class="box langkah">{f'<div class="nomor">{i}</div>' if nomor else ""}<div class="box-t">{t}</div><div class="box-d">{d}</div></div>'
        for i, (t, d) in enumerate(items, 1)
    )
    tulis(f'<div class="grid{kolom}">{isi}</div>')


def catatan(teks: str):
    tulis(f'<div class="note">{teks}</div>')


def gambar(nama: str, caption: str = ""):
    path = os.path.join(RESULT_DIR, nama)
    if os.path.exists(path):
        st.image(path, width="stretch", caption=caption or None)
    else:
        st.info(f"Gambar {nama} belum tersedia di folder assets/hasil/.")


def tampil_grafik(chart, key: str):
    with st.container(key=f"panel_{key}"):
        st.altair_chart(chart, width="stretch", theme=None)


def tabel(df: pd.DataFrame, judul_tabel="Lihat angka dalam tabel"):
    with st.expander(judul_tabel):
        d = df.copy()
        for c in d.columns:
            if pd.api.types.is_float_dtype(d[c]):
                d[c] = [koma(v) if pd.notna(v) else "" for v in d[c]]
            elif not pd.api.types.is_numeric_dtype(d[c]):
                d[c] = [re.sub(r"(\d)\.(\d)", r"\1,\2", str(v)) if pd.notna(v) else "" for v in d[c]]
        st.dataframe(d, width="stretch", hide_index=True)


@st.cache_data(show_spinner=False)
def data(nama: str, mtime: float, index_col=None) -> pd.DataFrame:
    return pd.read_csv(os.path.join("data", nama), index_col=index_col, encoding="utf-8-sig")


def baca(nama: str, index_col=None) -> pd.DataFrame:
    return data(nama, os.path.getmtime(os.path.join("data", nama)), index_col)


def rerata(teks) -> float:
    return float(str(teks).split("±")[0])


@st.cache_resource(show_spinner="Memuat model, mohon tunggu...")
def muat_model():
    return ModelBatik()


def muat_info() -> dict:
    if os.path.exists("motif_info.json"):
        with open("motif_info.json", encoding="utf-8") as f:
            return {tp.norm_key(k): v for k, v in json.load(f).items()}
    return {}


# ----------------------------------------------------------------------
# ANGKA UTAMA (dihitung dari folder data/, tidak ditulis tangan)
# ----------------------------------------------------------------------
peringkat = baca("peringkat_model.csv")
aug = baca("augmentasi_metrik.csv")
salah = baca("augmentasi_jumlah_salah.csv").set_index("Model")
uji = baca("augmentasi_uji_statistik.csv").set_index("Model")
_u = peringkat.set_index("Model").loc[UTAMA]
_a = aug.set_index("Model").loc[UTAMA]
ACC, ACC_STD = [koma(float(v)) for v in _u["Akurasi (%)"].split("±")]
SBL, SSD = koma(rerata(_a["Akurasi sebelum"])), koma(rerata(_a["Akurasi sesudah"]))
SELISIH = koma(float(_a["Akurasi selisih"]))
SALAH_SBL, SALAH_SSD = int(salah.loc[UTAMA, "Salah prediksi sebelum"]), int(salah.loc[UTAMA, "Salah prediksi sesudah"])
NAIK = int((aug["Akurasi selisih"].astype(float) > 0).sum())

motif_info = muat_info()
try:
    model = muat_model()
except Exception as e:  # noqa: BLE001
    st.error(f"Model tidak dapat dimuat. {e}")
    st.stop()
class_names = model.class_names
JML = len(class_names)

# ----------------------------------------------------------------------
# KEPALA HALAMAN
# ----------------------------------------------------------------------
tulis(
    f'''<div class="kepala">{tp.foto_kepala_html()}<div class="kepala-isi">{tp.undip_logo_html("kepala-logo")}<div><div class="kepala-inst"><b>{UNIVERSITY}</b><br>{FACULTY} · {PROGRAM}</div>
<div class="kepala-judul">Klasifikasi Motif Batik Indonesia</div>
<div class="kepala-meta">Penelitian tesis {RESEARCHER} · NIM {NIM}</div></div></div><div class="tumpal"></div></div>'''
)

# ----------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------
with st.sidebar:
    tulis(
        '<div class="side-brand"><div class="side-logo"></div><div><div class="side-brand-t">Batik Vision</div>'
        '<div class="side-brand-s">Klasifikasi motif batik</div></div></div><div class="side-h">Pengaturan Tampilan</div>'
    )
    top_k = st.slider("Jumlah kemungkinan motif", 1, JML, 3, help="Berapa banyak kemungkinan motif yang ditampilkan, urut dari yang paling mungkin.")
    show_gradcam = st.checkbox("Tampilkan peta Grad-CAM", value=True, help="Bagian foto yang paling berpengaruh pada keputusan model.")
    gradcam_alpha = st.slider(
        "Ketebalan warna peta", 0.0, 1.0, 0.45, 0.05, disabled=not show_gradcam,
        help="0 = hanya foto asli, 1 = hanya peta warna. Tidak mengubah hasil klasifikasi.",
    )
    tulis(
        '<div class="side-h">Informasi Model</div><dl class="side-dl">'
        f"<dt>Arsitektur</dt><dd>{UTAMA}</dd><dt>Jumlah kelas</dt><dd>{JML} motif</dd><dt>Akurasi uji</dt><dd>{ACC} ± {ACC_STD}%</dd>"
        f"<dt>Ambang keyakinan</dt><dd>{pct(AMBANG, 0)}</dd></dl>"
    )

tab_cls, tab_hasil, tab_about, tab_motif, tab_guide = st.tabs(
    ["Klasifikasi", "Hasil Penelitian", "Tentang Penelitian", "Daftar Motif", "Panduan"]
)


# ======================= TAB 1: KLASIFIKASI ============================
with tab_cls:
    judul("Klasifikasi Motif Batik", "Unggah foto kain batik yang terang, tajam, dan sebagian besar berisi motif. Sistem menampilkan nama motif, nilai keyakinan, dan peta fokus Grad-CAM.")
    berkas = st.file_uploader("Pilih foto (JPG, JPEG, PNG, BMP, JFIF, atau WEBP)", type=["jpg", "jpeg", "png", "bmp", "jfif", "webp"])

    if berkas is None:
        subjudul(f"{JML} Motif yang Dapat Dikenali", "")
        tulis(
            '<div class="tiles">'
            + "".join(f'<div class="tile" style="{tp.motif_bg_css(s)}"><span>{esc(nama_motif(s)[6:])}</span></div>' for s in sorted(class_names))
            + "</div>"
        )
    else:
        foto = None
        try:
            foto = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
        except Exception:  # noqa: BLE001
            st.error("Foto tidak dapat dibaca. Pastikan berkasnya gambar yang valid, lalu unggah lagi.")
        if foto is not None:
            with st.spinner("Menganalisis foto..."):
                probs, crop, cam = model.analisis(foto)
            urutan = np.argsort(probs)[::-1]
            slug, conf = class_names[urutan[0]], float(probs[urutan[0]])
            info = motif_info.get(tp.norm_key(slug), {})
            yakin = conf >= AMBANG

            k1, k2 = st.columns([1, 1.2], gap="medium")
            with k1:
                tulis('<div class="img-label">Foto yang diunggah</div>')
                with st.container(key="foto_unggah"):
                    st.image(foto, width="stretch")
            with k2:
                tulis('<div class="img-label">Hasil klasifikasi</div>')
                if not yakin:
                    tulis(
                        f'<div class="card"><div class="card-body"><div class="result-top"><div><div class="card-title">Hasil belum ditampilkan</div>'
                        f'<div class="result-name">Motif belum dapat dipastikan</div></div>'
                        f'<div class="ring" style="--p:{conf * 100:.1f};--c:#C0392B"><span>{pct(conf, 0)}</span></div></div>'
                        f'<div class="hint">Keyakinan model {pct(conf, 1)}, di bawah ambang {pct(AMBANG, 0)}. Silakan ambil foto ulang:</div>'
                        '<ul class="saran"><li>pakai cahaya yang cukup dan kamera yang fokus,</li><li>letakkan motif di tengah dan penuhi bingkai foto,</li>'
                        "<li>hindari lipatan kain, bayangan, dan tulisan.</li></ul>"
                        f'<div class="hint">Bisa juga motif ini tidak termasuk dalam {JML} motif yang dikenali model.</div></div></div>'
                    )
                asal = f'<span class="pill">{esc(info["asal"])}</span>' if info.get("asal") else ""
                desk = f'<div class="hint">{esc(info["deskripsi"])}</div>' if info.get("deskripsi") else ""
                if yakin:
                    tulis(
                        f'<div class="card"><div class="card-body"><div class="result-top"><div><div class="card-title">Motif terdeteksi</div>'
                        f'<div class="result-name">{esc(nama_motif(slug))}</div>{asal}</div>'
                        f'<div class="ring" style="--p:{conf * 100:.1f};--c:#2E7D4F"><span>{pct(conf, 0)}</span></div></div>{desk}'
                        f'<div style="margin-top:.9rem"><span class="badge badge-high">Keyakinan di atas ambang {pct(AMBANG, 0)}</span></div></div></div>'
                    )
                    batang = "".join(
                        f'<div class="bar-row"><div class="bar-label">{esc(nama_motif(class_names[i]))}</div><div class="bar-track">'
                        f'<div class="bar-fill{" top" if n == 0 else ""}" style="width:{probs[i] * 100:.1f}%"></div></div>'
                        f'<div class="bar-val">{pct(float(probs[i]), 1)}</div></div>'
                        for n, i in enumerate(urutan[:top_k])
                    )
                    tulis(f'<div class="card"><div class="card-body"><div class="card-title">{top_k} kemungkinan teratas</div>{batang}</div></div>')

            if yakin and show_gradcam:
                subjudul(
                    "Peta Fokus Grad-CAM",
                    f"Warna merah dan kuning menandai bagian yang paling berpengaruh pada prediksi “{nama_motif(slug)}”. Warna biru berpengaruh kecil.",
                )
                dasar, peta = gabung_peta(crop, cam, gradcam_alpha)
                g1, g2 = st.columns(2, gap="medium")
                g1.image(dasar, width="stretch", caption="Bagian tengah foto yang dibaca model (224 × 224 piksel)")
                g2.image(peta, width="stretch", caption="Foto yang sama dengan peta fokus Grad-CAM")
                with g2:
                    tulis('<div class="legend"></div><div class="legend-labels"><span>Pengaruh kecil</span><span>Pengaruh besar</span></div>')

            if yakin:
                semua = pd.DataFrame({
                    "Peringkat": range(1, JML + 1),
                    "Motif": [nama_motif(class_names[i]) for i in urutan],
                    "Kemungkinan": [pct(float(probs[i])) for i in urutan],
                })
                tabel(semua, f"Lihat kemungkinan semua {JML} motif")
            if yakin:
                catatan(
                    f"Hasil ini adalah prediksi model, bukan pengganti penilaian ahli batik. Model selalu memilih salah satu dari {JML} motif, "
                    "termasuk ketika foto berisi motif lain atau bukan batik."
                )

# ======================= TAB 2: HASIL PENELITIAN =======================
with tab_hasil:
    judul(
        "Hasil Penelitian",
        f"{UTAMA} memperoleh akurasi tertinggi di antara tujuh model. Semua model diuji pada 3.000 citra, 20 motif, dan pembagian data yang sama. Setiap citra diuji satu kali oleh model yang belum pernah melihatnya.",
    )
    h_model, h_aug, h_motif, h_cam = st.tabs(["Perbandingan model", "Sebelum dan sesudah augmentasi", "Hasil per motif", "Peta fokus Grad-CAM"])

    # ---------------------------------------------------- perbandingan model
    with h_model:
        angka([
            (f"{ACC}%", f"Akurasi {UTAMA}", f"Simpangan baku {ACC_STD} poin", True),
            (koma(rerata(_u["F1 makro (%)"])) + "%", "F1-score makro", "Gabungan presisi dan recall, rata-rata 20 motif", False),
            (koma(rerata(_u["Top-3 (%)"])) + "%", "Jawaban benar ada di 3 teratas", "Top-3 accuracy", False),
            (f"{SALAH_SSD} citra", "Salah prediksi", "Dari 3.000 citra uji", False),
        ])
        d = pd.DataFrame({
            "Model": peringkat["Model"],
            "Akurasi": [rerata(v) for v in peringkat["Akurasi (%)"]],
            "Std": [float(v.split("±")[1]) for v in peringkat["Akurasi (%)"]],
        })
        subjudul("Akurasi Tujuh Model", "Tiga model usulan menempati peringkat 1 sampai 3. Empat model lain adalah metode penelitian terdahulu yang dijalankan ulang pada data yang sama.")
        tampil_grafik(grafik.peringkat(d, UTAMA), "peringkat")
        catatan(
            "<b>Keterangan.</b> Tanda ± menunjukkan naik-turunnya hasil pada lima kali pengujian. "
            "ConvNeXt-Tiny unggul secara signifikan atas empat metode penelitian terdahulu. Terhadap EfficientNetV2-S selisihnya hanya 0,10 poin dan tidak signifikan, "
            "begitu juga terhadap MobileNetV2 usulan (1,07 poin). ConvNeXt-Tiny dipilih karena akurasi, F1-score, dan peringkat rata-ratanya paling tinggi."
        )
        tabel(peringkat[["Peringkat", "Model", "Akurasi (%)", "Presisi makro (%)", "Recall makro (%)", "F1 makro (%)", "Top-3 (%)", "Parameter (juta)", "Latensi (ms)"]])

        subjudul("Kriteria Kelayakan Model", "Kriteria ditetapkan sebelum hasil diketahui. Enam model CNN memenuhi ketiganya, sedangkan LBP-kNN belum.")
        angka([
            ("≥ 95%", "Rata-rata akurasi 5 fold", f"{UTAMA}: {ACC}%", False),
            ("≥ 95%", "Rata-rata F1-score makro", f"{UTAMA}: {koma(rerata(_u['F1 makro (%)']))}%", False),
            ("≤ 1 poin", "Simpangan baku antar-fold", f"{UTAMA}: {ACC_STD} poin", False),
        ], kolom=3)

        subjudul(
            "Pengaruh Fine-Tuning",
            "Pada tahap pertama hanya lapisan penjawab yang dilatih. Pada tahap kedua (fine-tuning) seluruh lapisan ikut disesuaikan dengan motif batik. "
            "Akurasi ConvNeXt-Tiny naik dari 93,83% menjadi 99,03%.",
        )
        ft = baca("finetuning.csv").rename(columns={"Sesudah fine-tuning + TTA (%)": "ssd", "Sebelum fine-tuning (%)": "sbl"})
        ft = ft[~ft["Model"].str.startswith("LBP")].copy()
        ft["sbl"], ft["ssd"] = ft["sbl"].map(rerata), ft["ssd"].map(rerata)
        ft = ft.sort_values("ssd", ascending=False)
        tampil_grafik(
            grafik.banding(ft, "Model", "sbl", "ssd", (45, 104), ("Sebelum fine-tuning", "Sesudah fine-tuning"), "Akurasi uji (%)"), "finetuning")

        subjudul("Perbandingan dengan Penelitian Terdahulu")
        pt = baca("penelitian_terdahulu.csv").iloc[:, [0, 1, 2, 3, 4]].copy()
        pt.columns = ["Penelitian", "Data di penelitian asli", "Metode", "Akurasi di penelitian asli (%)", "Akurasi pada data tesis ini (%)"]
        pt["Akurasi di penelitian asli (%)"] = [koma(v) if pd.notna(v) else "–" for v in pt["Akurasi di penelitian asli (%)"]]
        pt["Akurasi pada data tesis ini (%)"] = pt["Akurasi pada data tesis ini (%)"].str.replace(".", ",", regex=False)
        tulis('<div class="tabel-wrap">' + pt.to_html(index=False, border=0) + "</div>")
        st.caption("Akurasi di penelitian asli memakai data dan cara uji yang berbeda, jadi yang dapat dibandingkan langsung hanya kolom terakhir.")

    # ---------------------------------------------------- augmentasi
    with h_aug:
        subjudul(
            "Augmentasi Data",
            "Augmentasi membuat variasi baru dari citra latih: dipotong acak, dibalik, diputar, diubah warnanya, atau ditutup sebagian. "
            "Citra uji tidak pernah diubah. Untuk melihat pengaruhnya, setiap model dilatih dua kali: tanpa augmentasi dan dengan augmentasi.",
        )
        gambar("contoh_augmentasi.jpg", "Kolom paling kiri adalah citra asli. Lima kolom berikutnya adalah variasi yang dilihat model saat dilatih dengan augmentasi.")
        angka([
            (f"{SBL}%", "Sebelum augmentasi", f"{UTAMA}, {SALAH_SBL} citra salah prediksi", False),
            (f"{SSD}%", "Sesudah augmentasi", f"{UTAMA}, {SALAH_SSD} citra salah prediksi", True),
            (f"+{SELISIH} poin", "Kenaikan akurasi", f"{SALAH_SBL - SALAH_SSD} citra salah prediksi lebih sedikit", False),
            (f"{NAIK} dari {len(aug)}", "Model CNN yang akurasinya naik", "DenseNet169 turun 0,20 poin", False),
        ])

        subjudul("Perbandingan Enam Model CNN")
        pilih = st.radio("Metrik yang ditampilkan", ["Akurasi", "Presisi (makro)", "Recall (makro)", "F1 (makro)"], horizontal=True)
        d = pd.DataFrame({"Model": aug["Model"], "a": aug[f"{pilih} sebelum"].map(rerata), "b": aug[f"{pilih} sesudah"].map(rerata)})
        tampil_grafik(grafik.banding(d, "Model", "a", "b", (95, 100), judul=f"{pilih} (%), sumbu dimulai dari 95"), "aug_model")
        catatan(
            f"<b>Interpretasi.</b> Rata-rata akurasi {NAIK} dari {len(aug)} model naik sesudah augmentasi, tetapi kenaikannya kecil dan belum signifikan "
            f"secara statistik pada lima kali pengujian (nilai p = {koma(float(uji.loc[UTAMA, 'p']))} untuk {UTAMA}, batasnya 0,05). "
            "Akurasi sebelum augmentasi memang sudah tinggi, sehingga ruang untuk naik tinggal sedikit."
        )
        tabel(aug)

        subjudul("Hasil Setiap Fold", "Fold adalah satu kali pengujian dengan seperlima data sebagai citra uji. Lima fold mencakup semua citra.")
        m = st.selectbox("Pilih model", list(aug["Model"]), key="fold_model")
        f = baca("augmentasi_per_fold.csv")
        f = f[f["Model"] == m].assign(Fold=lambda x: "Fold " + x["Fold"].astype(str))
        tampil_grafik(grafik.banding(f, "Fold", "Akurasi sebelum", "Akurasi sesudah", (94, 100.4), judul="Akurasi uji (%), sumbu dimulai dari 94"), "aug_fold")

        subjudul(f"Kurva Pelatihan {UTAMA}", "Garis tebal adalah rata-rata lima fold, garis tipis adalah setiap fold.")
        kv = baca("kurva_validasi.csv")
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            tulis('<div class="box-t">Akurasi validasi (%), makin tinggi makin baik</div>')
            tampil_grafik(grafik.kurva(kv, "Akurasi validasi", (95.5, 100)), "kurva1")
        with c2:
            tulis('<div class="box-t">Loss validasi, makin rendah makin baik</div>')
            tampil_grafik(grafik.kurva(kv, "Loss validasi", (0.05, 0.25)), "kurva2")

    # ---------------------------------------------------- per motif
    with h_motif:
        pk = baca("augmentasi_per_kelas.csv").sort_values("F1 sesudah", ascending=False)
        sempurna = list(pk.loc[pk["F1 sesudah"] >= 100, "Kelas"])
        sulit = pk.tail(3)
        subjudul(
            "Kinerja per Motif",
            f"{len(sempurna)} motif mencapai F1-score 100%: {', '.join(sorted(sempurna))}. Tiga motif dengan nilai terendah adalah "
            + ", ".join(f"{k} ({koma(v)}%)" for k, v in zip(sulit["Kelas"][::-1], sulit["F1 sesudah"][::-1])) + ".",
        )
        tampil_grafik(grafik.banding(pk, "Kelas", "F1 sebelum", "F1 sesudah", (95, 100.5), judul="F1-score (%), sumbu dimulai dari 95", jarak=30), "f1")
        dF = pk["F1 selisih"]
        st.caption(f"Sesudah augmentasi, F1-score {int((dF > 0).sum())} motif naik, {int((dF == 0).sum())} tetap, dan {int((dF < 0).sum())} turun.")
        tabel(pk)

        subjudul("Confusion Matrix", "Setiap baris berisi 150 citra dari satu motif. Kotak biru adalah prediksi tepat, kotak oranye adalah prediksi salah.")
        kond = st.radio("Kondisi", ["Sesudah augmentasi", "Sebelum augmentasi"], horizontal=True, key="cm_kond")
        cm = baca("cm_sesudah.csv" if kond.startswith("Sesudah") else "cm_sebelum.csv", index_col=0)
        benar = int(np.trace(cm.values))
        tulis(f'<div class="lead"><b>{kond}:</b> {benar:,} citra benar dan {int(cm.values.sum()) - benar} citra salah.</div>'.replace(",", "."))
        tampil_grafik(grafik.confusion(cm), "cm")

        subjudul("Motif yang Sering Tertukar", "Dua belas pasangan teratas. Sebelah kiri panah adalah motif sebenarnya, sebelah kanan adalah prediksi model. Sidoluhur, Sidomukti, dan Sidomulyo sering tertukar karena sama-sama tersusun dari belah ketupat dengan titik halus.")
        tampil_grafik(grafik.batang_tertukar(baca("motif_tertukar.csv")), "tertukar")

    # ---------------------------------------------------- Grad-CAM
    with h_cam:
        subjudul(
            "Visualisasi Grad-CAM",
            "Grad-CAM mewarnai bagian citra yang memengaruhi keputusan model. Merah dan kuning berarti pengaruh besar, biru berarti pengaruh kecil. "
            "Di setiap pasangan, kiri adalah citra asli dan kanan adalah peta fokusnya.",
        )
        mode = st.radio("Contoh yang ditampilkan", ["Prediksi tepat, satu per motif", "Prediksi salah dengan keyakinan tertinggi"], horizontal=True)
        if mode.startswith("Prediksi tepat"):
            area = baca("gradcam_pengamatan.csv").set_index("Kelas")["Area yang disorot"]
            item = [(os.path.join("gradcam", c + ".jpg"), f"{nama_motif(c)}: {area[nama_motif(c)[6:]][0].lower() + area[nama_motif(c)[6:]][1:]}") for c in class_names]
        else:
            gs = baca("gradcam_salah.csv")
            item = [(os.path.join("salah", r["File"]), f"Sebenarnya {r['Sebenarnya']}, diprediksi {r['Prediksi']} ({koma(r['Confidence (%)'], 0)}%)") for _, r in gs.iterrows()]
        for i in range(0, len(item), 2):
            for kol, (nama, ket) in zip(st.columns(2, gap="medium"), item[i:i + 2]):
                with kol:
                    gambar(nama, ket)

        catatan(
            "Pada sebagian besar motif, sorotan berada pada ornamen utama, bukan pada latar atau tepi citra. "
            "Pada prediksi yang salah, sorotan jatuh pada ornamen yang mirip dengan motif hasil prediksi."
        )

# ======================= TAB 3: TENTANG PENELITIAN =====================
with tab_about:
    judul(THESIS_TITLE, f"{RESEARCHER} · NIM {NIM} · {PROGRAM}, {FACULTY}, {UNIVERSITY}")

    subjudul("Alur Penelitian")
    langkah([
        ("Data", "3.000 citra dari 20 motif, masing-masing 150 citra, dari Dataset Batik Indonesia di Kaggle."),
        ("Pembagian data", "5-fold cross-validation. Citra yang hampir kembar dikunci di fold yang sama."),
        ("Augmentasi", "Citra latih divariasikan dan dipakai 3 kali per epoch. Citra uji tidak diubah."),
        ("Pelatihan", "Dua tahap: melatih lapisan penjawab, lalu fine-tuning seluruh lapisan."),
        ("Evaluasi", "Metrik, kriteria kelayakan, uji statistik, dan peta fokus Grad-CAM."),
    ], 5)

    subjudul("Kerangka Sistem Informasi", "Model divalidasi lebih dahulu, baru dipakai untuk memprediksi citra dari pengguna.")
    langkah([
        ("Masukan", "Satu citra kain batik yang diunggah pengguna."),
        ("Proses", f"{UTAMA} menghitung kemungkinan {JML} motif, lalu keyakinannya dibandingkan dengan ambang {pct(AMBANG, 0)}."),
        ("Keluaran", "Nama motif, nilai keyakinan, dan peta Grad-CAM. Jika di bawah ambang, sistem meminta foto ulang."),
    ], 3, nomor=False)

    subjudul("Data Latih dan Data Uji", "Jumlah berikut berlaku untuk setiap fold. Lima fold membuat setiap citra diuji tepat satu kali.")
    angka([
        ("± 2.157", "Citra latih asli", "Sebelum augmentasi", False),
        ("± 6.471", "Sampel latih per epoch", "Sesudah augmentasi, 3 variasi per citra", False),
        ("± 240", "Citra validasi", "Untuk memilih epoch terbaik", False),
        ("± 600", "Citra uji", "Sekitar 30 citra per motif", False),
    ])
    with st.expander("Lihat contoh MixUp dan CutMix"):
        gambar("contoh_mixup_cutmix.jpg", "Dua citra latih digabung menjadi satu, dan labelnya ikut digabung. Teknik ini mencegah model hanya menghafal citra latih.")
    with st.expander("Lihat pengaturan pelatihan ConvNeXt-Tiny"):
        st.markdown(
            "- **Bobot awal:** `convnext_tiny.fb_in22k_ft_in1k` (ImageNet-22k), 27,84 juta parameter\n"
            "- **Ukuran masukan:** 224 × 224 piksel\n"
            "- **Epoch maksimum:** 4 (tahap 1) dan 20 (tahap 2), berhenti lebih awal setelah 7 epoch tanpa perbaikan\n"
            "- **Optimizer:** AdamW, laju belajar 0,0002, weight decay 0,05, batch 64\n"
            "- **Regularisasi:** label smoothing 0,1, MixUp/CutMix, drop path, dropout, dan moving average bobot 0,998\n"
            "- **Saat menguji:** rata-rata dari citra asli dan tiga versi baliknya (test-time augmentation)\n"
            "- **Perangkat:** Kaggle, 2 GPU Tesla T4, PyTorch 2.11, timm 1.0.30, seed 42"
        )
    catatan(
        f"<b>Model yang dipasang di website ini</b> adalah {UTAMA} dari fold 4, dengan akurasi {koma(model.info['akurasi_uji_fold'] * 100)}% pada citra uji fold tersebut. "
        f"Angka {ACC}% adalah rata-rata kelima fold."
    )

    subjudul("Abstrak")
    abs_id, abs_en = st.tabs(["Bahasa Indonesia", "English"])
    for tab, berkas_abs in ((abs_id, "abstrak_id.md"), (abs_en, "abstrak_en.md")):
        with tab, open(os.path.join("data", berkas_abs), encoding="utf-8") as f:
            st.markdown(f.read())


# ======================= TAB 4: DAFTAR MOTIF ===========================
def cocok(slug: str, q: str) -> bool:
    """Cocok jika ada kata pada nama motif atau daerah asal yang diawali huruf yang diketik."""
    teks = f"{nama_motif(slug)} {motif_info.get(tp.norm_key(slug), {}).get('asal', '')}".lower()
    return re.search(r"\b" + re.escape(q), teks) is not None


@st.fragment  # hanya galeri yang dimuat ulang saat mengetik
def galeri():
    label, contoh = "Cari motif atau daerah asal", "Contoh: parang, Cirebon, Jawa Barat"
    q = (st_keyup(label, placeholder=contoh, debounce=250, key="cari_motif") if st_keyup else st.text_input(label, placeholder=contoh)) or ""
    daftar = [s for s in sorted(class_names) if not q.strip() or cocok(s, q.strip().lower())]
    if not daftar:
        st.info("Tidak ada motif yang cocok. Coba kata lain, misalnya nama daerah.")
        return
    kartu = []
    for s in daftar:
        i, n = motif_info.get(tp.norm_key(s), {}), esc(nama_motif(s))
        asal = f'<span class="pill">{esc(i["asal"])}</span>' if i.get("asal") else ""
        kartu.append(
            f'<div class="mcard"><details class="zoom"><summary title="Klik untuk memperbesar"><div class="mcard-banner" style="{tp.motif_bg_css(s)}"></div>'
            f'<span class="zoom-hint">Perbesar</span></summary><div class="zoom-pop">{tp.zoom_html(s)}<div class="zoom-title">{n}</div>'
            f'<div class="zoom-close">Klik di mana saja untuk menutup</div></div></details><div class="mcard-body"><div class="motif-name">{n}</div>{asal}'
            f'<div class="motif-desc">{esc(i.get("deskripsi", "Keterangan belum tersedia."))}</div></div></div>'
        )
    tulis(f'<div class="mgrid">{"".join(kartu)}</div>')


with tab_motif:
    judul(f"{JML} Motif Batik", "Foto pada kartu adalah contoh dari dataset penelitian. Klik foto untuk memperbesar.")
    galeri()

# ======================= TAB 5: PANDUAN ================================
with tab_guide:
    judul("Panduan Penggunaan")
    langkah([
        ("Unggah foto", "Buka tab Klasifikasi, lalu pilih atau seret foto kain batik ke kotak unggah."),
        ("Baca hasilnya", "Lihat nama motif, tingkat keyakinan, dan kemungkinan motif lain."),
        ("Periksa peta fokus", "Pastikan warna merah dan kuning berada di motif kain, bukan di latar."),
    ], 3)
    with st.expander("Tips agar hasil lebih baik", expanded=True):
        st.markdown(
            "- Gunakan foto yang **terang dan tajam**.\n"
            "- Letakkan **motif di tengah foto**, karena model membaca bagian tengahnya.\n"
            "- Hindari lipatan, pantulan cahaya, dan tulisan yang menutupi motif.\n"
            "- Jika motif belum dapat dipastikan, coba foto bagian kain yang lain."
        )
    with st.expander("Cara membaca tingkat keyakinan"):
        st.markdown(
            f"- **{pct(AMBANG, 0)} ke atas:** nama motif, kemungkinan lain, dan peta fokus ditampilkan.\n"
            f"- **Di bawah {pct(AMBANG, 0)}:** motif belum dapat dipastikan, dan sistem meminta foto ulang.\n\n"
            f"Keyakinan tinggi bukan jaminan benar. Dalam pengujian, ambang ini menahan 11 dari {SALAH_SSD} prediksi yang salah, sedangkan 18 lainnya tetap ditampilkan. "
            "Karena itu, periksa juga peta fokusnya."
        )
    with st.expander("Apa itu Grad-CAM?"):
        st.markdown(
            "Grad-CAM adalah teknik *Explainable AI* yang menunjukkan bagian foto yang paling memengaruhi keputusan model dalam bentuk peta warna. "
            "Dengan peta ini, pengguna dapat menilai apakah model memperhatikan motif kain atau bagian lain yang tidak relevan."
        )
    with st.expander("Keterbatasan sistem"):
        st.markdown(
            f"- Model hanya mengenali **{JML} motif** pada tab Daftar Motif. Foto di luar itu tetap diberi prediksi terdekat.\n"
            f"- Akurasi {ACC}% diukur pada foto dari dataset yang sama. Hasil pada foto dari kamera atau pencahayaan lain bisa lebih rendah.\n"
            "- Sistem ini prototipe penelitian dan bukan pengganti penilaian ahli batik."
        )

tulis(
    f'<div class="app-footer"><div class="tumpal"></div>{tp.undip_logo_html("footer-logo")}<div class="f1">{THESIS_TITLE}</div>'
    f'<div class="f2">{RESEARCHER} · {PROGRAM}<br>{FACULTY}, {UNIVERSITY} · © 2026</div></div>'
)
