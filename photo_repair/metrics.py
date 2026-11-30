"""Метрики якості: MSE, PSNR, SSIM (віконний), статистики зображення."""
import math

import numpy as np

from .methods import to_gray

MAX_PSNR = 99.0   # значення для ідентичних зображень (щоб уникнути inf у CSV/JSON)


def _check_same_shape(a, b):
    if a.shape != b.shape:
        raise ValueError("зображення мають різні розміри")


def mse(a, b):
    """Середньоквадратична помилка."""
    _check_same_shape(a, b)
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff * diff))


def psnr(a, b):
    """Піковий сигнал/шум у дБ (MAX = 255); для ідентичних зображень MAX_PSNR."""
    err = mse(a, b)
    if err == 0.0:
        return MAX_PSNR
    return min(MAX_PSNR, 10.0 * math.log10(255.0 ** 2 / err))


def _box_mean(arr, k):
    """Середнє у всіх вікнах k x k (через інтегральне зображення)."""
    integral = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    integral = np.pad(integral, ((1, 0), (1, 0)))
    sums = (integral[k:, k:] - integral[:-k, k:]
            - integral[k:, :-k] + integral[:-k, :-k])
    return sums / (k * k)


def ssim(a, b, window=7):
    """SSIM у ковзному рівномірному вікні window x window за яскравістю.

    Якщо зображення менше за вікно, SSIM рахується по всьому зображенню.
    """
    _check_same_shape(a, b)
    x = to_gray(a).astype(np.float64)
    y = to_gray(b).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    if min(x.shape) < window:
        mu_x, mu_y = x.mean(), y.mean()
        var_x, var_y = x.var(), y.var()
        cov = ((x - mu_x) * (y - mu_y)).mean()
        return float((2 * mu_x * mu_y + c1) * (2 * cov + c2)
                     / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)))
    mu_x, mu_y = _box_mean(x, window), _box_mean(y, window)
    var_x = _box_mean(x * x, window) - mu_x ** 2
    var_y = _box_mean(y * y, window) - mu_y ** 2
    cov = _box_mean(x * y, window) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * cov + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return float(np.mean(num / den))


def image_stats(img):
    """Середнє, стандартне відхилення та ентропія (біт) яскравості."""
    gray = to_gray(img)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    prob = hist[hist > 0] / hist.sum()
    return {
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "entropy": float(-(prob * np.log2(prob)).sum()),
    }
