"""Bilder einlesen und in ein pipeline-taugliches Format bringen.

Die Pipeline rechnet mit RGB-PIL-Bildern. Hochgeladen wird aber alles
Mögliche: HEIC vom iPhone, TIFF vom Scanner, PNG mit Transparenz, JPEG mit
EXIF-Drehung. Diese Datei macht daraus immer dasselbe.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

HEIC_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"}
HEIF_REGISTERED = False


class ImageFormatError(ValueError):
    """Datei ist kein lesbares Bild (oder ein Format ohne Decoder)."""


def is_heic(data: bytes, name: str = "") -> bool:
    """HEIC/HEIF an Magic Bytes oder Endung erkennen."""
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in HEIC_BRANDS:
        return True
    return Path(name).suffix.lower() in {".heic", ".heif"}


def _register_heif() -> bool:
    """pillow-heif einmal registrieren, damit PIL HEIC öffnen kann."""
    global HEIF_REGISTERED
    if HEIF_REGISTERED:
        return True
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
        HEIF_REGISTERED = True
        return True
    except Exception:
        return False


def _heic_via_sips(data: bytes) -> Image.Image:
    """Fallback ohne pillow-heif: macOS konvertiert selbst."""
    sips = shutil.which("sips")
    if not sips:
        raise ImageFormatError(
            "HEIC/HEIF wird nicht unterstützt. Installiere `pillow-heif` "
            "(`pip install pillow-heif`) oder speichere das Foto als JPG."
        )
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "input.heic"
        target = Path(tmp) / "output.jpg"
        source.write_bytes(data)
        subprocess.run(
            [sips, "-s", "format", "jpeg", str(source), "--out", str(target)],
            check=True, capture_output=True,
        )
        with Image.open(target) as converted:
            converted.load()
            return converted.copy()


def _open(data: bytes, name: str) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            return image.copy()
    except (UnidentifiedImageError, OSError):
        if is_heic(data, name):
            if _register_heif():
                try:
                    with Image.open(io.BytesIO(data)) as image:
                        image.load()
                        return image.copy()
                except Exception:
                    pass
            return _heic_via_sips(data)
        raise ImageFormatError(
            "Datei konnte nicht gelesen werden. Unterstützt: JPG, PNG, WEBP, "
            "BMP, TIFF, HEIC/HEIF. Defekte oder sehr exotische Dateien vorher "
            "in JPG umwandeln."
        ) from None


def normalize_image(data: bytes, name: str = "") -> Image.Image:
    """Bytes → RGB-Bild, EXIF-Drehung angewendet, Transparenz auf Weiss."""
    image = _open(data, name)
    if getattr(image, "is_animated", False):
        try:
            image.seek(0)
        except EOFError:
            pass

    image = ImageOps.exif_transpose(image)

    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        image = background.convert("RGB")
    elif image.mode != "RGB":
        image = image.convert("RGB")

    if image.width < 16 or image.height < 16:
        raise ImageFormatError("Bild ist zu klein (weniger als 16 px).")
    return image


def to_jpeg_bytes(image: Image.Image, max_side: int = 3000, quality: int = 90) -> bytes:
    """Für Download/Anzeige: RGB-JPEG, optional verkleinert."""
    out = image.convert("RGB")
    if max_side and max(out.size) > max_side:
        out = out.copy()
        out.thumbnail((max_side, max_side), Image.LANCZOS)
    buffer = io.BytesIO()
    out.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue()
