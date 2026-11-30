"""Генерація демонстраційної вибірки синтетичних зображень (для запуску з нуля)."""
import os

import numpy as np

from .imageio_utils import save_image


def make_demo_images(directory, count=10, height=192, width=256):
    """Створює count детермінованих зображень: градієнт, фігури, текстура."""
    os.makedirs(directory, exist_ok=True)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    paths = []
    for index in range(count):
        rng = np.random.default_rng(1000 + index)
        c_start = rng.uniform(20, 120, 3)
        c_end = rng.uniform(120, 240, 3)
        t_axis = (xx / width) if index % 2 == 0 else (yy / height)
        img = c_start * (1 - t_axis[..., None]) + c_end * t_axis[..., None]
        for _ in range(4):
            color = rng.uniform(0, 255, 3)
            if rng.random() < 0.5:
                cx, cy = rng.uniform(0, width), rng.uniform(0, height)
                radius = rng.uniform(15, 45)
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 < radius ** 2
            else:
                x0, y0 = rng.uniform(0, width - 40), rng.uniform(0, height - 30)
                mask = ((xx > x0) & (xx < x0 + rng.uniform(30, 80))
                        & (yy > y0) & (yy < y0 + rng.uniform(20, 60)))
            img[mask] = color
        texture = np.sin(xx / (3.0 + index)) * np.cos(yy / (4.0 + index))
        img += 8.0 * texture[..., None]
        arr = np.rint(np.clip(img, 0, 255)).astype(np.uint8)
        path = os.path.join(directory, f"demo_{index + 1:02d}.png")
        save_image(path, arr)
        paths.append(path)
    return paths
