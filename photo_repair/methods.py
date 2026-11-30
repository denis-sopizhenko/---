"""Ручні реалізації класичних методів обробки зображень на NumPy.

Жодних готових функцій комп'ютерного зору: лише масиви й арифметика.
Усі методи приймають та повертають масиви uint8 форми (H, W) або (H, W, 3).
"""
import functools

import numpy as np

_LUMA = np.array([0.299, 0.587, 0.114])


def to_gray(img):
    """RGB -> відтінки сірого за вагами ITU-R BT.601 (2D-масив лишається як є)."""
    if img.ndim == 2:
        return img.copy()
    gray = img.astype(np.float64) @ _LUMA
    return np.rint(np.clip(gray, 0, 255)).astype(np.uint8)


def _per_plane(func):
    """Декоратор: застосовує 2D-метод до кожного каналу кольорового зображення."""
    @functools.wraps(func)
    def wrapper(img, *args, **kwargs):
        if img.ndim == 3:
            planes = [func(img[..., c], *args, **kwargs)
                      for c in range(img.shape[2])]
            return np.stack(planes, axis=-1)
        return func(img, *args, **kwargs)
    return wrapper


def _check_size(size):
    if not isinstance(size, int) or size < 1 or size % 2 == 0:
        raise ValueError("size має бути непарним цілим числом >= 1")


def _window_stack(plane, size):
    """Повертає стек усіх зсувів size x size (крайні пікселі дублюються)."""
    _check_size(size)
    radius = size // 2
    padded = np.pad(plane, radius, mode="edge")
    height, width = plane.shape
    shifts = [padded[dy:dy + height, dx:dx + width]
              for dy in range(size) for dx in range(size)]
    return np.stack(shifts, axis=0)


# --------------------------------------------------------------- фільтрація
@_per_plane
def median_filter(img, size=3):
    """Медіанний фільтр size x size (сортування значень вікна, середній елемент)."""
    stack = _window_stack(img, size)
    ordered = np.sort(stack, axis=0)
    return ordered[stack.shape[0] // 2].astype(np.uint8)


# ------------------------------------------------------ гістограмна корекція
def hist_equalize(img):
    """Гістограмне вирівнювання. Для кольорового фото вирівнюється яскравість."""
    if img.ndim == 3:
        luma = to_gray(img)
        luma_eq = hist_equalize(luma)
        ratio = (luma_eq.astype(np.float64) + 1.0) / (luma.astype(np.float64) + 1.0)
        out = img.astype(np.float64) * ratio[..., None]
        return np.rint(np.clip(out, 0, 255)).astype(np.uint8)
    hist = np.bincount(img.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    cdf_min = cdf[cdf > 0][0]
    total = img.size
    if total == cdf_min:                 # однотонне зображення
        return img.copy()
    lut = np.rint((cdf - cdf_min) / (total - cdf_min) * 255.0)
    return np.clip(lut, 0, 255).astype(np.uint8)[img]


# ---------------------------------------------------------------- сегментація
def otsu_threshold(gray):
    """Поріг Оцу: максимум міжкласової дисперсії за гістограмою."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    prob = hist / hist.sum()
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    denom = omega * (1.0 - omega)
    valid = denom > 1e-12
    sigma_b = np.zeros(256)
    sigma_b[valid] = (mu[-1] * omega[valid] - mu[valid]) ** 2 / denom[valid]
    return int(np.argmax(sigma_b))


def otsu_segment(img):
    """Бінарна сегментація: піксель > поріг Оцу -> 255, інакше 0."""
    gray = to_gray(img)
    return np.where(gray > otsu_threshold(gray), 255, 0).astype(np.uint8)


# ------------------------------------------------------------ колірна корекція
def gray_world(img):
    """Баланс білого за гіпотезою «сірого світу»: середні канали вирівнюються."""
    if img.ndim == 2:
        return img.copy()
    x = img.astype(np.float64)
    means = x.reshape(-1, 3).mean(axis=0)
    target = means.mean()
    safe = np.where(means > 0, means, 1.0)
    scale = np.where(means > 0, target / safe, 1.0)
    return np.rint(np.clip(x * scale, 0, 255)).astype(np.uint8)


# ------------------------------------------------------------ контурний аналіз
def sobel_edges(img, scale=0.25):
    """Оператор Собеля: модуль градієнта, помножений на scale (0.25 -> крок 255 дає 255)."""
    gray = to_gray(img).astype(np.float64)
    padded = np.pad(gray, 1, mode="edge")
    height, width = gray.shape

    def shift(dy, dx):
        return padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]

    gx = (shift(-1, 1) + 2 * shift(0, 1) + shift(1, 1)
          - shift(-1, -1) - 2 * shift(0, -1) - shift(1, -1))
    gy = (shift(1, -1) + 2 * shift(1, 0) + shift(1, 1)
          - shift(-1, -1) - 2 * shift(-1, 0) - shift(-1, 1))
    magnitude = np.hypot(gx, gy) * scale
    return np.rint(np.clip(magnitude, 0, 255)).astype(np.uint8)


# ------------------------------------------------------ морфологічна обробка
@_per_plane
def dilate(img, size=3):
    """Дилатація: максимум у вікні size x size."""
    return _window_stack(img, size).max(axis=0)


@_per_plane
def erode(img, size=3):
    """Ерозія: мінімум у вікні size x size."""
    return _window_stack(img, size).min(axis=0)


def opening(img, size=3):
    """Відкриття: ерозія, потім дилатація."""
    return dilate(erode(img, size), size)


def closing(img, size=3):
    """Закриття: дилатація, потім ерозія."""
    return erode(dilate(img, size), size)
