"""Реєстр методів і виконання пайплайнів (послідовність щонайменше 3 стадій)."""
import time

import numpy as np

from . import methods

# назва методу -> (функція, категорія за розділом «Теоретичні відомості»)
METHODS = {
    "median_filter": (methods.median_filter, "фільтрація"),
    "hist_equalize": (methods.hist_equalize, "гістограмна корекція"),
    "otsu_segment": (methods.otsu_segment, "сегментація"),
    "gray_world": (methods.gray_world, "колірна корекція"),
    "sobel_edges": (methods.sobel_edges, "контурний аналіз"),
    "closing": (methods.closing, "морфологічна обробка"),
    "opening": (methods.opening, "морфологічна обробка"),
    "dilate": (methods.dilate, "морфологічна обробка"),
    "erode": (methods.erode, "морфологічна обробка"),
}


def validate_pipeline(stages):
    """Перевіряє вимоги: >= 3 стадій, відомі методи, кожна стадія з іншої категорії."""
    if len(stages) < 3:
        raise ValueError("пайплайн має містити щонайменше 3 стадії")
    categories = []
    for stage in stages:
        name = stage.get("method")
        if name not in METHODS:
            raise ValueError(f"невідомий метод: {name}")
        categories.append(METHODS[name][1])
    if len(set(categories)) != len(categories):
        raise ValueError("кожна стадія має бути з іншої категорії")


def run_pipeline(img, stages):
    """Виконує стадії послідовно без ручних кроків.

    Повертає список кортежів (метод, категорія, результат, мілісекунди).
    """
    validate_pipeline(stages)
    results = []
    current = img
    for stage in stages:
        name = stage["method"]
        func, category = METHODS[name]
        started = time.perf_counter()
        try:
            current = func(current, **stage.get("params", {}))
        except TypeError as exc:
            raise ValueError(f"некоректні параметри методу {name}: {exc}") from exc
        elapsed = (time.perf_counter() - started) * 1000.0
        current = np.asarray(current, dtype=np.uint8)
        results.append((name, category, current, elapsed))
    return results
