"""Bahan tampilan: ikon, pola batik (SVG), foto motif, dan gaya halaman (assets/gaya.css)."""
import base64
import io
import math
import os
from functools import lru_cache
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageOps


def make_favicon(size: int = 128):
    """Ikon tab browser: medali batik emas di atas kotak navy (digambar dengan PIL)."""
    try:
        k = 4
        S = size * k
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, S - 1, S - 1], radius=S // 4, fill=(20, 48, 79, 255))
        c = S / 2
        all_pts = []
        for angle in range(0, 360, 45):
            a = math.radians(angle)
            pts = []
            for t in range(0, 361, 10):
                x = 0.085 * S * math.cos(math.radians(t))
                y = -0.26 * S + 0.19 * S * math.sin(math.radians(t))
                pts.append((c + x * math.cos(a) - y * math.sin(a), c + x * math.sin(a) + y * math.cos(a)))
            all_pts.append(pts)
        # isi kelopak semi-transparan digambar di lapisan terpisah agar menyatu dengan latar navy
        overlay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for pts in all_pts:
            od.polygon(pts, fill=(212, 175, 55, 80))
        img = Image.alpha_composite(img, overlay)
        d = ImageDraw.Draw(img)
        for pts in all_pts:
            d.line(pts, fill=(244, 228, 166, 255), width=2 * k, joint="curve")
        r = 0.44 * S
        d.ellipse([c - r, c - r, c + r, c + r], outline=(212, 175, 55, 255), width=3 * k)
        r = 0.065 * S
        d.ellipse([c - r, c - r, c + r, c + r], fill=(244, 228, 166, 255))
        return img.resize((size, size), Image.LANCZOS)
    except Exception:  # noqa: BLE001
        return "🧵"



GOLD = "#D4AF37"


def _svg(inner: str, w: int, h: int, bg=None, viewbox=None) -> str:
    rect = f"<rect width='{w}' height='{h}' fill='{bg}'/>" if bg else ""
    vb = viewbox or f"0 0 {w} {h}"
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' "
        f"viewBox='{vb}'>{rect}{inner}</svg>"
    )


def _uri(svg: str) -> str:
    return "data:image/svg+xml;utf8," + quote(svg, safe="")


def p_kawung(fg, bg, op=1.0):
    inner = (
        f"<g fill='none' stroke='{fg}' stroke-width='1.6' opacity='{op}'>"
        "<ellipse cx='24' cy='11' rx='8' ry='11'/><ellipse cx='24' cy='37' rx='8' ry='11'/>"
        "<ellipse cx='11' cy='24' rx='11' ry='8'/><ellipse cx='37' cy='24' rx='11' ry='8'/></g>"
        f"<circle cx='24' cy='24' r='2.6' fill='{fg}' opacity='{op}'/>"
    )
    return _svg(inner, 48, 48, bg)


def p_parang(fg, bg, op=1.0):
    line = "M0 40 C10 30 10 20 20 20 C30 20 30 10 40 0"
    inner = (
        f"<g fill='none' stroke='{fg}' stroke-width='2.6' stroke-linecap='round' opacity='{op}'>"
        f"<path d='{line}'/><path d='{line}' transform='translate(0 -20)'/>"
        f"<path d='{line}' transform='translate(0 20)'/></g>"
        f"<g fill='{fg}' opacity='{op}'><circle cx='20' cy='20' r='1.8'/><circle cx='0' cy='40' r='1.8'/>"
        "<circle cx='40' cy='0' r='1.8'/></g>"
    )
    return _svg(inner, 40, 40, bg)


def p_cloud(fg, bg, op=1.0):
    inner = (
        f"<g fill='none' stroke='{fg}' stroke-width='2' stroke-linecap='round' opacity='{op}'>"
        "<path d='M6 36 C3 22 18 17 25 24 C27 11 46 9 50 22 C61 20 64 33 55 37 Z'/>"
        "<path d='M14 34 C13 27 20 25 24 29 C26 22 36 22 38 28'/>"
        "<path d='M32 33 a4 4 0 1 1 4 -4'/></g>"
    )
    return _svg(inner, 64, 44, bg)


def p_ceplok(fg, bg, op=1.0):
    inner = (
        f"<g fill='none' stroke='{fg}' stroke-width='1.6' opacity='{op}'>"
        "<circle cx='22' cy='9' r='7'/><circle cx='22' cy='35' r='7'/>"
        "<circle cx='9' cy='22' r='7'/><circle cx='35' cy='22' r='7'/>"
        "<polygon points='22,15 29,22 22,29 15,22'/></g>"
        f"<g fill='{fg}' opacity='{op}'><circle cx='22' cy='22' r='2.4'/><circle cx='0' cy='0' r='2'/>"
        "<circle cx='44' cy='0' r='2'/><circle cx='0' cy='44' r='2'/><circle cx='44' cy='44' r='2'/></g>"
    )
    return _svg(inner, 44, 44, bg)


def p_floral(fg, bg, op=1.0):
    petals = "".join(
        f"<ellipse cx='0' cy='-10' rx='4.5' ry='9' transform='rotate({a})'/>" for a in range(0, 360, 60)
    )
    inner = (
        f"<g transform='translate(28 28)' fill='none' stroke='{fg}' stroke-width='1.5' opacity='{op}'>{petals}</g>"
        f"<g fill='{fg}' opacity='{op}'><circle cx='28' cy='28' r='3.2'/><circle cx='0' cy='0' r='2.2'/>"
        "<circle cx='56' cy='0' r='2.2'/><circle cx='0' cy='56' r='2.2'/><circle cx='56' cy='56' r='2.2'/></g>"
    )
    return _svg(inner, 56, 56, bg)


def p_tambal(fg, bg, op=1.0):
    inner = (
        f"<g stroke='{fg}' stroke-width='1.5' opacity='{op}'>"
        f"<rect x='2' y='2' width='26' height='26' fill='none'/><path d='M2 2 L28 28 M28 2 L2 28' fill='none'/>"
        f"<rect x='32' y='2' width='26' height='26' fill='{fg}' fill-opacity='.28'/>"
        f"<rect x='2' y='32' width='26' height='26' fill='{fg}' fill-opacity='.28'/>"
        f"<rect x='32' y='32' width='26' height='26' fill='none'/><path d='M45 32 L58 45 L45 58 L32 45 Z' fill='none'/></g>"
    )
    return _svg(inner, 60, 60, bg)


def p_dots(fg, bg, op=1.0):
    inner = (
        f"<g fill='{fg}' opacity='{op}'><circle cx='5.5' cy='5.5' r='2.4'/>"
        "<circle cx='16.5' cy='16.5' r='2.4'/></g>"
    )
    return _svg(inner, 22, 22, bg)


KIND_FN = {
    "kawung": p_kawung,
    "parang": p_parang,
    "cloud": p_cloud,
    "ceplok": p_ceplok,
    "floral": p_floral,
    "tambal": p_tambal,
    "dots": p_dots,
}

def norm_key(slug) -> str:
    """'batik_bokor_kencono' / 'Batik Bokor Kencono' / 'batik-bokor-kencono' -> 'bokor-kencono'."""
    key = str(slug).strip().lower().replace("_", "-").replace(" ", "-")
    while "--" in key:
        key = key.replace("--", "-")
    if key.startswith("batik-"):
        key = key[6:]
    return key


# kunci (tanpa awalan 'batik-') -> (jenis pola, warna latar, warna garis)
MOTIF_STYLE = {
    "betawi": ("tambal", "#7A1F1F", "#F2C94C"),
    "buketan": ("floral", "#1F3A5F", "#F3E2C7"),
    "bokor-kencono": ("floral", "#5E1F3C", "#F0C96B"),
    "dayak": ("tambal", "#17301F", "#E0A458"),
    "jlamprang": ("kawung", "#0B3C49", "#F2C14E"),
    "kawung": ("kawung", "#3B2412", "#D9A441"),
    "liong": ("cloud", "#7A1F1F", "#F2C94C"),
    "mega-mendung": ("cloud", "#162B55", "#D8A94A"),
    "parang": ("parang", "#3E2616", "#E2B766"),
    "sekarjagad": ("tambal", "#46235A", "#F5CBA7"),
    "sidoluhur": ("ceplok", "#5A1F1F", "#E7B96A"),
    "sidomukti": ("ceplok", "#6B3A12", "#F0C875"),
    "sidomulyo": ("ceplok", "#7A4A2B", "#F3E2C7"),
    "singa-barong": ("cloud", "#1F3B4D", "#E8B04B"),
    "srikaton": ("floral", "#5B3A1E", "#E9A23B"),
    "tribusono": ("floral", "#1F3A5F", "#E8C27A"),
    "tujuh-rupa": ("floral", "#8A2D4B", "#FBE3A5"),
    "tuntrum": ("floral", "#2F2A24", "#E6C27A"),
    "wahyu-tumurun": ("kawung", "#4B1E1E", "#E0B25A"),
    "wirasat": ("ceplok", "#2C3E50", "#F4D58D"),
}
DEFAULT_STYLE = ("dots", "#1E3A5F", "#D4AF37")

# Foto contoh motif (opsional). Taruh file di assets/motif/ dengan nama kelas,
# mis. batik_parang.jpg. Jika tidak ada, kartu memakai pola ilustrasi.
MOTIF_PHOTO_DIR = os.path.join("assets", "motif")
PHOTO_EXTS = (".jpg", ".jpeg", ".png", ".webp")


@lru_cache(maxsize=1)
def photo_index() -> dict:
    idx = {}
    if os.path.isdir(MOTIF_PHOTO_DIR):
        for fn in sorted(os.listdir(MOTIF_PHOTO_DIR)):
            stem, ext = os.path.splitext(fn)
            if ext.lower() in PHOTO_EXTS:
                idx.setdefault(norm_key(stem), os.path.join(MOTIF_PHOTO_DIR, fn))
    return idx


@lru_cache(maxsize=None)
def photo_uri(key: str):
    path = photo_index().get(key)
    if not path:
        return None
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((420, 420))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=76)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001
        return None


@lru_cache(maxsize=None)
def motif_bg_css(slug: str, opacity: float = 0.9) -> str:
    key = norm_key(slug)
    uri = photo_uri(key)
    if uri:
        return (
            f"background-color:#2B2118;background-image:url('{uri}');"
            "background-size:cover;background-position:center;"
        )
    kind, bg, fg = MOTIF_STYLE.get(key, DEFAULT_STYLE)
    pattern = _uri(KIND_FN[kind](fg, None, opacity))
    return f"background-color:{bg};background-image:url('{pattern}');"


@lru_cache(maxsize=None)
def kawung_uri(warna: str, op: float) -> str:
    return _uri(p_kawung(warna, None, op))


@lru_cache(maxsize=None)
def tumpal_uri(isi: str, garis: str) -> str:
    """Tumpal: deretan segitiga yang lazim menghiasi tepi kain batik."""
    inner = (
        f"<path d='M0 22 L14 2 L28 22 Z' fill='{isi}'/><path d='M7 22 L14 11 L21 22 Z' fill='{garis}'/>"
        f"<circle cx='0' cy='6' r='1.8' fill='{isi}'/><circle cx='28' cy='6' r='1.8' fill='{isi}'/>"
        f"<rect y='21' width='28' height='1.5' fill='{isi}'/>"
    )
    return _uri(_svg(inner, 28, 22))


@lru_cache(maxsize=None)
def bunga_uri(warna: str) -> str:
    """Bunga kawung kecil untuk judul dan nomor langkah."""
    kelopak = "".join(f"<ellipse cx='0' cy='-11.5' rx='3.9' ry='7' transform='rotate({a})'/>" for a in range(0, 360, 45))
    return _uri(_svg(f"<g fill='{warna}'>{kelopak}<circle r='3.2'/></g>", 40, 40, None, viewbox="-20 -20 40 40"))


# Foto pada kepala halaman: dua baris yang bergerak pelan berlawanan arah.
BARIS_FOTO = (
    ("mega-mendung", "kawung", "tujuh-rupa", "parang", "sidomukti", "buketan"),
    ("singa-barong", "sidoluhur", "betawi", "wirasat", "jlamprang", "dayak"),
)


@lru_cache(maxsize=1)
def css_foto_kepala() -> str:
    aturan = []
    for kunci in sum(BARIS_FOTO, ()):
        path = photo_index().get(kunci)
        if not path:
            continue
        with Image.open(path) as im:
            im = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (200, 150))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=74)
        aturan.append(f".fk-{kunci}{{background-image:url(data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()})}}")
    return "".join(aturan)


def foto_kepala_html() -> str:
    baris = "".join(
        f'<div class="fk-baris b{n}">' + "".join(f'<i class="fk fk-{k}"></i>' for k in isi * 2) + "</div>"
        for n, isi in enumerate(BARIS_FOTO)
    )
    return f'<div class="fk-wadah" aria-hidden="true">{baris}</div>'


@lru_cache(maxsize=None)
def logo_uri() -> str:
    petals = "".join(
        f"<ellipse cx='0' cy='-22' rx='9' ry='18' transform='rotate({a})'/>" for a in range(0, 360, 45)
    )
    inner = (
        f"<g fill='{GOLD}' fill-opacity='.28' stroke='#F4E4A6' stroke-width='2.4'>{petals}</g>"
        f"<circle r='46' fill='none' stroke='{GOLD}' stroke-width='3.2'/>"
        "<circle r='6.5' fill='#F4E4A6'/>"
    )
    return _uri(_svg(inner, 100, 100, None, viewbox="-50 -50 100 100"))


@lru_cache(maxsize=None)
def zoom_html(slug: str) -> str:
    """Isi pop-up: foto utuh (tidak terpotong), atau pola ilustrasi jika foto tidak ada."""
    path = photo_index().get(norm_key(slug))
    if path:
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((640, 640))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=80)
            data = base64.b64encode(buf.getvalue()).decode()
            return f'<img class="zoom-img" src="data:image/jpeg;base64,{data}" alt="Contoh motif">'
        except Exception:  # noqa: BLE001
            pass
    return f'<div class="zoom-img zoom-pattern" style="{motif_bg_css(slug)}"></div>'




@lru_cache(maxsize=None)
def logo_undip_uri() -> str:
    """Logo Undip dari assets/logo_undip.png, diperkecil agar halaman ringan."""
    try:
        with Image.open(os.path.join("assets", "logo_undip.png")) as im:
            im = im.convert("RGBA")
            im.thumbnail((160, 160))
            buf = io.BytesIO()
            im.save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001
        return ""


def undip_logo_html(css_class: str) -> str:
    uri = logo_undip_uri()
    return f'<div class="{css_class}"><img src="{uri}" alt="Logo Universitas Diponegoro"></div>' if uri else ""


def css() -> str:
    with open(os.path.join("assets", "gaya.css"), encoding="utf-8") as f:
        teks = f.read()
    return (
        "<style>"
        + teks.replace("__KAWUNG_GELAP__", kawung_uri("#D4AF37", 0.17))
        .replace("__KAWUNG_TERANG__", kawung_uri("#8B5A2B", 0.075))
        .replace("__TUMPAL__", tumpal_uri("#D4AF37", "#14304F"))
        .replace("__BUNGA__", bunga_uri("#B8922A"))
        .replace("__BUNGA_TERANG__", bunga_uri("#F1DC9A")).replace("__LOGO__", logo_uri())
        + css_foto_kepala()
        + "</style>"
    )
