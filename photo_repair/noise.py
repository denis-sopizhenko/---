"""Додавання шуму з фіксованим seed (для відтворюваності експериментів)."""
import numpy as np


def add_gaussian_noise(img, sigma, seed=0):
    """Адитивний гаусів шум із середньоквадратичним відхиленням sigma."""
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)
    return np.rint(np.clip(noisy, 0, 255)).astype(np.uint8)


def add_salt_pepper(img, amount, seed=0):
    """Імпульсний шум «сіль і перець»: частка amount пікселів стає 0 або 255."""
    if not 0.0 <= amount <= 1.0:
        raise ValueError("amount має бути в межах 0..1")
    rng = np.random.default_rng(seed)
    out = img.copy()
    height, width = img.shape[:2]
    hit = rng.random((height, width)) < amount
    salt = rng.random((height, width)) < 0.5
    out[hit & salt] = 255
    out[hit & ~salt] = 0
    return out


def apply_noise(img, scenario):
    """Застосовує сценарій шуму зі словника конфігурації."""
    kind = scenario.get("type", "none")
    seed = int(scenario.get("seed", 0))
    if kind == "none":
        return img.copy()
    if kind == "gaussian":
        return add_gaussian_noise(img, float(scenario.get("sigma", 15)), seed)
    if kind == "salt_pepper":
        return add_salt_pepper(img, float(scenario.get("amount", 0.05)), seed)
    raise ValueError(f"невідомий тип шуму: {kind}")
