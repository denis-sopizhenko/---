"""Безпечне читання й запис зображень (Pillow лише для введення/виведення)."""
import os

import numpy as np
from PIL import Image, ImageOps


class ImageLoadError(Exception):
    """Файл не вдалося прочитати як зображення."""


def load_image(path):
    """Читає файл як RGB uint8 (H, W, 3); кидає ImageLoadError для поганих файлів."""
    try:
        if os.path.getsize(path) == 0:
            raise ImageLoadError("порожній файл")
        with Image.open(path) as handle:
            handle = ImageOps.exif_transpose(handle)
            arr = np.array(handle.convert("RGB"), dtype=np.uint8)
    except ImageLoadError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageLoadError(f"не вдалося прочитати: {exc}") from exc
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ImageLoadError("порожнє зображення")
    return arr


def save_image(path, arr):
    """Зберігає масив uint8 (2D або RGB) у файл, створюючи теки."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    Image.fromarray(arr).save(path)
