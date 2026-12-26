"""Grafik hasil penelitian (Altair). Semua angka dibaca dari folder data/."""
import math

import altair as alt
import pandas as pd

SEBELUM, SESUDAH = "#C46A1B", "#2A6099"   # warna tetap untuk dua kondisi
NETRAL, TINTA, REDUP, GARIS = "#A9B8C8", "#1F2937", "#4B5563", "#EAE3D3"


def koma(x, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def _gaya(c, tinggi=None):
    if tinggi:
        c = c.properties(height=tinggi)
    return (
        c.configure(background="transparent", padding={"left": 4, "top": 4, "right": 14, "bottom": 4}, font="Source Sans, Source Sans Pro, Segoe UI, sans-serif")
        .configure_view(stroke=None)
        .configure_axis(labelFontSize=14, titleFontSize=14, labelColor=TINTA, titleColor=REDUP, titleFontWeight="normal",
                        gridColor=GARIS, domain=False, ticks=False, labelLimit=230, labelPadding=8)
        .configure_legend(orient="top", labelFontSize=14, title=None, labelColor=TINTA, symbolSize=130, symbolOpacity=1)
    )


def peringkat(df: pd.DataFrame, unggulan: str):
    """Batang akurasi semua model, model terbaik diberi warna."""
    d = df.copy()
    d["Teks"] = [f"{koma(a)} ± {koma(s)}" for a, s in zip(d["Akurasi"], d["Std"])]
    urut = list(d.sort_values("Akurasi", ascending=False)["Model"])
    y = alt.Y("Model:N", sort=urut, title=None)
    dasar = alt.Chart(d)
    batang = dasar.mark_bar(size=20, cornerRadiusEnd=4).encode(
        y=y,
        x=alt.X("Akurasi:Q", scale=alt.Scale(domain=[0, 118]), axis=alt.Axis(values=[0, 25, 50, 75, 100]), title="Akurasi uji (%)"),
        color=alt.condition(alt.datum.Model == unggulan, alt.value(SESUDAH), alt.value(NETRAL)),
        tooltip=["Model", alt.Tooltip("Teks", title="Akurasi (%)")],
    )
    label = dasar.mark_text(align="left", dx=7, fontSize=13, color=TINTA).encode(y=y, x="Akurasi:Q", text="Teks:N")
    return _gaya(batang + label, 34 * len(d) + 40)


def banding(df: pd.DataFrame, baris: str, a: str, b: str, domain, nama=("Sebelum augmentasi", "Sesudah augmentasi"),
            judul="Nilai (%)", urut=None, jarak=38):
    """Titik sebelum dan sesudah yang dihubungkan garis, satu baris per model / fold / motif."""
    d = df[[baris, a, b]].rename(columns={baris: "Baris", a: "a", b: "b"}).copy()
    d["Baris"] = d["Baris"].astype(str)
    d["lo"], d["hi"] = d[["a", "b"]].min(axis=1), d[["a", "b"]].max(axis=1)
    d["tlo"] = [koma(v) if abs(x - y) > 1e-9 else "" for v, x, y in zip(d["lo"], d["a"], d["b"])]
    d["thi"] = d["hi"].map(koma)
    d["Sebelum"], d["Sesudah"] = d["a"].map(koma), d["b"].map(koma)
    d["Selisih"] = [("+" if y > x else "") + koma(y - x) for x, y in zip(d["a"], d["b"])]
    urut = urut or list(d["Baris"])
    y = alt.Y("Baris:N", sort=urut, title=None, axis=alt.Axis(grid=False))
    langkah = 10 if domain[1] - domain[0] > 20 else 1
    awal = math.ceil(domain[0] / langkah) * langkah
    sumbu = alt.Axis(values=list(range(awal, min(100, math.floor(domain[1])) + 1, langkah)), format="d")
    skala = alt.Scale(domain=list(domain), nice=False)
    tip = [alt.Tooltip("Baris", title=" "), alt.Tooltip("Sebelum", title=nama[0]), alt.Tooltip("Sesudah", title=nama[1]), "Selisih"]
    dasar = alt.Chart(d)
    garis = dasar.mark_rule(strokeWidth=3, color="#C9D1DA").encode(y=y, x=alt.X("lo:Q", scale=skala, axis=sumbu, title=judul), x2="hi:Q", tooltip=tip)
    p = d.melt(id_vars=["Baris", "Sebelum", "Sesudah", "Selisih"], value_vars=["a", "b"], var_name="k", value_name="Nilai")
    p["Kondisi"] = p["k"].map({"a": nama[0], "b": nama[1]})
    titik = alt.Chart(p).mark_point(filled=True, size=130, opacity=1, stroke="white", strokeWidth=1.5).encode(
        y=y, x=alt.X("Nilai:Q", scale=skala, axis=sumbu, title=judul),
        color=alt.Color("Kondisi:N", title=None, scale=alt.Scale(domain=list(nama), range=[SEBELUM, SESUDAH])),
        shape=alt.Shape("Kondisi:N", title=None, scale=alt.Scale(domain=list(nama), range=["circle", "square"])),
        tooltip=tip,
    )
    kiri = dasar.mark_text(align="right", dx=-11, fontSize=13, color=REDUP).encode(y=y, x="lo:Q", text="tlo:N")
    kanan = dasar.mark_text(align="left", dx=11, fontSize=13, color=TINTA).encode(y=y, x="hi:Q", text="thi:N")
    return _gaya(garis + titik + kiri + kanan, jarak * len(d) + 40)


def confusion(cm: pd.DataFrame):
    """Confusion matrix: diagonal (benar) biru, di luar diagonal (salah) oranye, nol dikosongkan."""
    kelas = list(cm.columns)
    d = cm.rename_axis("Sebenarnya").reset_index().melt("Sebenarnya", var_name="Prediksi", value_name="Jumlah")
    d["Hasil"] = ["Benar" if s == p else ("Salah" if n else "Kosong") for s, p, n in zip(d["Sebenarnya"], d["Prediksi"], d["Jumlah"])]
    x = alt.X("Prediksi:N", sort=kelas, title="Hasil prediksi", axis=alt.Axis(labelAngle=-50, orient="bottom"))
    y = alt.Y("Sebenarnya:N", sort=kelas, title="Motif sebenarnya")
    kotak = alt.Chart(d).mark_rect(stroke="white", strokeWidth=2, cornerRadius=3).encode(
        x=x, y=y,
        color=alt.Color("Hasil:N", legend=None, scale=alt.Scale(domain=["Benar", "Salah", "Kosong"], range=[SESUDAH, "#F3C9A0", "#F6F1E6"])),
        tooltip=["Sebenarnya", "Prediksi", alt.Tooltip("Jumlah", title="Jumlah citra")],
    )
    teks = alt.Chart(d[d["Jumlah"] > 0]).mark_text(fontSize=13).encode(
        x=x, y=y, text="Jumlah:Q", color=alt.condition(alt.datum.Hasil == "Benar", alt.value("white"), alt.value(TINTA)),
        tooltip=["Sebenarnya", "Prediksi", alt.Tooltip("Jumlah", title="Jumlah citra")],
    )
    return _gaya(kotak + teks, 640)


def kurva(df: pd.DataFrame, kolom: str, domain):
    """Garis tipis = tiap fold; garis tebal = rata-rata selama kelima fold masih berlatih."""
    skala_w = alt.Scale(domain=["Sebelum augmentasi", "Sesudah augmentasi"], range=[SEBELUM, SESUDAH])
    d = df.rename(columns={kolom: "Nilai"})
    d["Grup"] = d["Kondisi"] + d["Fold"].astype(str)
    r = d.groupby(["Kondisi", "Epoch"])["Nilai"].agg(["mean", "size"]).reset_index()
    r = r[r["size"] == 5].rename(columns={"mean": "Nilai"})
    r["Rata-rata"] = [koma(v, 2 if v > 1 else 3) for v in r["Nilai"]]
    x = alt.X("Epoch:Q", title="Putaran latihan (epoch) fine-tuning", scale=alt.Scale(domain=[0, 21], nice=False),
              axis=alt.Axis(values=[1, 5, 10, 15, 20], grid=False))
    y = alt.Y("Nilai:Q", scale=alt.Scale(domain=list(domain), clamp=True), title=None,
              axis=alt.Axis(labelExpr="replace(datum.label, '.', ',')", tickCount=5))
    w = alt.Color("Kondisi:N", title=None, scale=skala_w)
    tipis = alt.Chart(d).mark_line(strokeWidth=1, opacity=0.28, clip=True).encode(x=x, y=y, color=w, detail="Grup:N")
    tebal = alt.Chart(r).mark_line(strokeWidth=2.6, point=alt.OverlayMarkDef(size=45)).encode(
        x=x, y=y, color=w, tooltip=["Kondisi", "Epoch", "Rata-rata"])
    return _gaya(tipis + tebal, 290)


def batang_tertukar(df: pd.DataFrame):
    d = df.copy()
    d["Pasangan"] = d["Kelas sebenarnya"] + " → " + d["Diprediksi sebagai"]
    n = "Jumlah (gabungan seed)"
    d = d.rename(columns={n: "Jumlah"})
    y = alt.Y("Pasangan:N", sort=list(d["Pasangan"]), title=None)
    dasar = alt.Chart(d)
    b = dasar.mark_bar(size=16, cornerRadiusEnd=4, color=SEBELUM).encode(
        y=y, x=alt.X("Jumlah:Q", title="Jumlah citra (dari 150 citra per motif)", scale=alt.Scale(domain=[0, 3.3]),
                     axis=alt.Axis(values=[0, 1, 2, 3], format="d")), tooltip=["Pasangan", "Jumlah"])
    t = dasar.mark_text(align="left", dx=6, fontSize=13, color=TINTA).encode(y=y, x="Jumlah:Q", text="Jumlah:Q")
    return _gaya(b + t, 30 * len(d) + 40)
