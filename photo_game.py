#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ФОТО-РЕМОНТ — гра для корекції фотографій.

Ви обираєте фото з комп'ютера, гра випадково «псує» його параметри
(яскравість, контраст, насиченість, температуру, відтінок, гаму),
а ваше завдання — за обмежений час повернути фото до вигляду оригіналу
за допомогою повзунків. Чим ближчий результат до оригіналу
(метрики PSNR, SSIM, MSE), тим більше балів.

Усі алгоритми обробки написані вручну на NumPy.
Pillow використовується лише для читання/запису/показу зображень.

Запуск:   python photo_game.py
Залежності: pip install numpy pillow   (tkinter входить до стандартного Python)
"""

import json
import math
import os
import random
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image, ImageOps, ImageTk

# ----------------------------------------------------------------------------
#  Налаштування
# ----------------------------------------------------------------------------
BG = "#150d2e"
PANEL = "#241650"
PANEL2 = "#31206b"
ACCENT = "#ff4fa3"
CYAN = "#32e0ff"
YELLOW = "#ffd23f"
GREEN = "#4cf29a"
TEXT = "#f4eeff"
MUTED = "#a99bd6"

PREVIEW_W, PREVIEW_H = 460, 340     # розмір вікон попереднього перегляду
MAX_FULL_SIDE = 2400                # обмеження розміру повного зображення
AUTO_WIN_MATCH = 97.0               # % збігу для дострокової перемоги
HIGHSCORE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "photo_game_highscore.json")
SAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")

# (ключ, назва, мін, макс, значення за замовчуванням, крок, колір)
PARAMS = [
    ("bright", "Яскравість", -100, 100, 0, 1, "#ffd23f"),
    ("contrast", "Контраст", 0.3, 2.2, 1.0, 0.01, "#ff4fa3"),
    ("sat", "Насиченість", 0.0, 2.2, 1.0, 0.01, "#4cf29a"),
    ("temp", "Температура (холод ↔ тепло)", -80, 80, 0, 1, "#ff8a3d"),
    ("tint", "Відтінок (зелений ↔ пурпур)", -80, 80, 0, 1, "#c77dff"),
    ("gamma", "Гама", 0.4, 2.5, 1.0, 0.01, "#32e0ff"),
]
DEFAULTS = {p[0]: p[4] for p in PARAMS}

# назва: (секунд, скільки параметрів зіпсовано, секунд показу еталона
#         (None = завжди), кількість «підглядань»)
DIFFICULTIES = {
    "Легко": (90, 2, None, 0),
    "Середньо": (60, 4, None, 0),
    "Важко": (45, 6, 6, 3),
}


# ----------------------------------------------------------------------------
#  Обробка зображень (вручну, NumPy)
# ----------------------------------------------------------------------------
def apply_params(img, p):
    """Застосовує набір параметрів корекції до RGB-зображення (uint8).

    Порядок: баланс кольору -> яскравість -> контраст -> гама -> насиченість.
    """
    x = img.astype(np.float32)
    t = p["temp"] / 200.0
    g = p["tint"] / 200.0
    x[..., 0] *= 1.0 + t            # червоний: тепліше
    x[..., 2] *= 1.0 - t            # синій: холодніше
    x[..., 1] *= 1.0 - g            # зелений: відтінок
    x += p["bright"]                # яскравість
    x = (x - 128.0) * p["contrast"] + 128.0   # контраст відносно середини
    x = np.clip(x, 0.0, 255.0)
    x = 255.0 * np.power(x / 255.0, 1.0 / p["gamma"])   # гама
    gray = x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gray = gray[..., None]
    x = gray + (x - gray) * p["sat"]                     # насиченість
    return np.rint(np.clip(x, 0.0, 255.0)).astype(np.uint8)


def correct_params(img, c):
    """Застосовує корекцію гравця до зіпсованого фото.

    Значення повзунків c інтуїтивні (яскравість +, контраст >1 тощо).
    Внутрішньо вони перетворюються на точно зворотну операцію до apply_params:
    якщо повзунки виставлені «правильно», фото повертається до оригіналу.
    """
    d = {"bright": -c["bright"], "temp": -c["temp"], "tint": -c["tint"],
         "contrast": 1.0 / c["contrast"], "sat": 1.0 / max(c["sat"], 0.05),   # захист від ділення на нуль
         "gamma": 1.0 / c["gamma"]}
    x = img.astype(np.float32)
    gray = (x @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[..., None]
    x = gray + (x - gray) / d["sat"]                       # скасувати насиченість
    x = np.clip(x, 0.0, 255.0)
    x = 255.0 * np.power(x / 255.0, d["gamma"])            # скасувати гаму
    x = (x - 128.0) / d["contrast"] + 128.0                # скасувати контраст
    x -= d["bright"]                                       # скасувати яскравість
    x[..., 0] /= 1.0 + d["temp"] / 200.0                   # скасувати баланс кольору
    x[..., 2] /= 1.0 - d["temp"] / 200.0
    x[..., 1] /= 1.0 - d["tint"] / 200.0
    return np.rint(np.clip(x, 0.0, 255.0)).astype(np.uint8)


def mse(a, b):
    """Середньоквадратична помилка між двома зображеннями."""
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(d * d))


def psnr(a, b):
    """Піковий сигнал/шум у дБ (для 8-бітних зображень MAX = 255)."""
    m = mse(a, b)
    if m < 1e-10:
        return 99.0
    return 10.0 * math.log10(255.0 ** 2 / m)


def ssim_global(a, b):
    """Глобальний SSIM (за яскравістю) за формулою зі звіту."""
    w = np.array([0.299, 0.587, 0.114])
    x = a.astype(np.float64) @ w
    y = b.astype(np.float64) @ w
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    cov = ((x - mx) * (y - my)).mean()
    return float(((2 * mx * my + c1) * (2 * cov + c2)) /
                 ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2)))


def match_percent(a, b):
    """Загальний % збігу: 60% від PSNR (18..38 дБ) + 40% від SSIM."""
    ps = min(max((psnr(a, b) - 18.0) / 20.0, 0.0), 1.0)
    ss = min(max(ssim_global(a, b), 0.0), 1.0)
    return 100.0 * (0.6 * ps + 0.4 * ss)


def make_distortion(rng, n):
    """Випадково «псує» n параметрів; повертає словник значень."""
    d = dict(DEFAULTS)
    for k in rng.sample(list(DEFAULTS), n):
        s = rng.choice((-1, 1))
        if k == "bright":
            d[k] = s * rng.uniform(30, 70)
        elif k in ("temp", "tint"):
            d[k] = s * rng.uniform(25, 55)
        elif k == "contrast":
            d[k] = rng.uniform(0.5, 0.7) if s < 0 else rng.uniform(1.4, 1.8)
        elif k == "sat":
            d[k] = rng.uniform(0.5, 0.7) if s < 0 else rng.uniform(1.5, 1.8)
        elif k == "gamma":
            d[k] = rng.uniform(0.55, 0.75) if s < 0 else rng.uniform(1.4, 1.8)
    return d


def demo_image():
    """Запасне зображення (захід сонця), якщо фото не обрано."""
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    top = np.array([40, 70, 160], np.float32)
    bot = np.array([255, 170, 90], np.float32)
    t = (yy / h)[..., None]
    img = top * (1 - t) + bot * t
    d = np.sqrt((xx - 450) ** 2 + (yy - 260) ** 2)
    sun = np.clip(1 - d / 70.0, 0, 1)[..., None]
    img = img * (1 - sun) + np.array([255, 245, 190], np.float32) * sun
    hill1 = 340 + 30 * np.sin(xx / 70.0)
    hill2 = 390 + 25 * np.sin(xx / 45.0 + 2)
    img[yy > hill1] = (30, 90, 60)
    img[yy > hill2] = (15, 55, 40)
    return np.clip(img, 0, 255).astype(np.uint8)


def load_image(path):
    """Завантажує файл як RGB-масив, враховуючи орієнтацію EXIF."""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im).convert("RGB")
    if max(im.size) > MAX_FULL_SIDE:
        im.thumbnail((MAX_FULL_SIDE, MAX_FULL_SIDE), Image.LANCZOS)
    return np.array(im, dtype=np.uint8)


def pick_sample_photo(directory=SAMPLE_DIR, exclude=None, rng=random):
    """Випадково обирає фото з теки directory (не повторює exclude, якщо є вибір).

    Повертає (масив, ім'я файлу) або None, якщо тека порожня чи недоступна.
    Пошкоджені файли пропускаються.
    """
    try:
        names = sorted(n for n in os.listdir(directory)
                       if n.lower().endswith(IMAGE_EXTS))
    except OSError:
        return None
    if exclude in names and len(names) > 1:
        names.remove(exclude)
    rng.shuffle(names)
    for name in names:
        try:
            return load_image(os.path.join(directory, name)), name
        except (OSError, ValueError, SyntaxError):
            continue
    return None


def fit_preview(arr):
    """Зменшує масив до розміру вікна перегляду (зберігаючи пропорції)."""
    im = Image.fromarray(arr)
    im.thumbnail((PREVIEW_W, PREVIEW_H), Image.LANCZOS)
    return np.array(im, dtype=np.uint8)


# ----------------------------------------------------------------------------
#  Гра
# ----------------------------------------------------------------------------
class PhotoGame(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ФОТО-РЕМОНТ — гра для корекції фото")
        self.configure(bg=BG)
        self.geometry("1060x800")
        self.minsize(1000, 760)

        self.full = demo_image()          # повне оригінальне фото
        self.photo_name = "демо-зображення"
        self.custom_photo = False         # True, якщо гравець обрав власний файл
        self.sample_name = None           # останнє випадкове фото з теки images/
        self.difficulty = tk.StringVar(value="Середньо")
        self.highscore = self._load_highscore()

        self.running = False
        self.after_id = None
        self.tk_imgs = {}

        self._build_menu()
        self._build_game()
        self._build_result()
        self.use_random_photo()
        self.show("menu")

    # ---------------------------------------------------------- допоміжні
    def _load_highscore(self):
        try:
            with open(HIGHSCORE_FILE, "r", encoding="utf-8") as f:
                return int(json.load(f).get("best", 0))
        except Exception:
            return 0

    def _save_highscore(self):
        try:
            with open(HIGHSCORE_FILE, "w", encoding="utf-8") as f:
                json.dump({"best": self.highscore}, f)
        except Exception:
            pass

    def show(self, name):
        for fr in (self.menu_fr, self.game_fr, self.result_fr):
            fr.pack_forget()
        {"menu": self.menu_fr, "game": self.game_fr,
         "result": self.result_fr}[name].pack(fill="both", expand=True)

    def btn(self, parent, text, cmd, color=ACCENT, fg="#150d2e", size=13):
        b = tk.Button(parent, text=text, command=cmd, bg=color, fg=fg,
                      activebackground=YELLOW, activeforeground=fg,
                      font=("Segoe UI", size, "bold"), relief="flat",
                      bd=0, padx=18, pady=8, cursor="hand2")
        return b

    def to_tk(self, arr, key):
        self.tk_imgs[key] = ImageTk.PhotoImage(Image.fromarray(arr))
        return self.tk_imgs[key]

    # ---------------------------------------------------------------- меню
    def _build_menu(self):
        f = self.menu_fr = tk.Frame(self, bg=BG)
        tk.Label(f, text="📷 ФОТО-РЕМОНТ", bg=BG, fg=ACCENT,
                 font=("Segoe UI", 38, "bold")).pack(pady=(40, 0))
        tk.Label(f, text="Поверни зіпсоване фото до оригіналу — поки не вийшов час!",
                 bg=BG, fg=CYAN, font=("Segoe UI", 15)).pack(pady=(4, 24))

        card = tk.Frame(f, bg=PANEL, padx=30, pady=24)
        card.pack(padx=40)

        self.menu_preview = tk.Label(card, bg=PANEL)
        self.menu_preview.grid(row=0, column=0, rowspan=6, padx=(0, 28))
        self._update_menu_preview()

        self.photo_lbl = tk.Label(card, text="", bg=PANEL, fg=YELLOW,
                                  font=("Segoe UI", 12, "bold"))
        self.photo_lbl.grid(row=0, column=1, sticky="w")
        self._update_photo_label()

        photo_row = tk.Frame(card, bg=PANEL)
        photo_row.grid(row=1, column=1, sticky="we", pady=(8, 16))
        self.btn(photo_row, "📂 Своє фото", self.choose_photo, CYAN,
                 size=12).pack(side="left", padx=(0, 8))
        self.btn(photo_row, "🎲 Випадкове фото", self.use_random_photo, YELLOW,
                 size=12).pack(side="left")

        tk.Label(card, text="Складність:", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 13, "bold")).grid(row=2, column=1, sticky="w")
        colors = {"Легко": GREEN, "Середньо": YELLOW, "Важко": ACCENT}
        row = tk.Frame(card, bg=PANEL)
        row.grid(row=3, column=1, sticky="w", pady=6)
        for name in DIFFICULTIES:
            tk.Radiobutton(row, text=name, value=name, variable=self.difficulty,
                           command=self._update_diff_info, indicatoron=False,
                           bg=PANEL2, fg=TEXT, selectcolor=colors[name],
                           activebackground=colors[name], font=("Segoe UI", 12, "bold"),
                           padx=14, pady=6, bd=0, cursor="hand2").pack(side="left", padx=4)
        self.diff_info = tk.Label(card, text="", bg=PANEL, fg=MUTED,
                                  font=("Segoe UI", 11), justify="left")
        self.diff_info.grid(row=4, column=1, sticky="w", pady=(4, 12))
        self._update_diff_info()

        self.btn(card, "▶  ПОЧАТИ ГРУ", self.start_game, ACCENT,
                 size=16).grid(row=5, column=1, sticky="we")

        tk.Label(f, text="Як грати: гра випадково псує параметри фото. "
                         "Крутіть повзунки справа, щоб відновити вигляд оригіналу.\n"
                         "Чим більший збіг (PSNR/SSIM) і більше залишилось часу — тим більше балів.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 11)).pack(pady=24)
        self.best_lbl = tk.Label(f, text="", bg=BG, fg=YELLOW,
                                 font=("Segoe UI", 14, "bold"))
        self.best_lbl.pack()
        self._update_best()

    def _update_menu_preview(self):
        small = fit_preview(self.full)
        im = Image.fromarray(small)
        im.thumbnail((380, 290), Image.LANCZOS)
        self.menu_preview.configure(image=self.to_tk(np.array(im), "menu"))

    def _update_photo_label(self):
        self.photo_lbl.configure(text=f"Фото: {self.photo_name}")

    def _update_best(self):
        self.best_lbl.configure(text=f"🏆 Рекорд: {self.highscore}")

    def _update_diff_info(self):
        secs, n, hide, peeks = DIFFICULTIES[self.difficulty.get()]
        txt = f"⏱ {secs} с   •   зіпсовано параметрів: {n}"
        if hide:
            txt += f"\n👁 еталон зникає через {hide} с, підглядань: {peeks}"
        else:
            txt += "\n👁 еталон завжди перед очима"
        self.diff_info.configure(text=txt)

    def use_random_photo(self):
        """Режим «випадкове фото»: бере наступний кадр із теки images/ (або демо)."""
        picked = pick_sample_photo(exclude=self.sample_name)
        if picked:
            self.full, self.sample_name = picked
            self.photo_name = f"🎲 {self.sample_name}"
        else:
            self.full, self.sample_name = demo_image(), None
            self.photo_name = "демо-зображення (теку images/ не знайдено)"
        self.custom_photo = False
        self._update_photo_label()
        self._update_menu_preview()

    def choose_photo(self):
        path = filedialog.askopenfilename(
            title="Оберіть фото",
            filetypes=[("Зображення", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                       ("Усі файли", "*.*")])
        if not path:
            return
        try:
            self.full = load_image(path)
        except Exception as e:
            messagebox.showerror("Помилка", f"Не вдалося відкрити файл:\n{e}")
            return
        self.photo_name = os.path.basename(path)
        self.custom_photo = True
        self._update_photo_label()
        self._update_menu_preview()

    # ---------------------------------------------------------------- гра
    def _build_game(self):
        f = self.game_fr = tk.Frame(self, bg=BG)

        top = tk.Frame(f, bg=BG)
        top.pack(fill="x", padx=20, pady=(14, 4))
        self.time_lbl = tk.Label(top, text="⏱ 0", bg=BG, fg=YELLOW,
                                 font=("Segoe UI", 26, "bold"))
        self.time_lbl.pack(side="left")
        self.match_lbl = tk.Label(top, text="Збіг: 0%", bg=BG, fg=GREEN,
                                  font=("Segoe UI", 26, "bold"))
        self.match_lbl.pack(side="right")

        self.time_bar = tk.Canvas(f, height=14, bg=PANEL, highlightthickness=0)
        self.time_bar.pack(fill="x", padx=20, pady=2)
        self.match_bar = tk.Canvas(f, height=14, bg=PANEL, highlightthickness=0)
        self.match_bar.pack(fill="x", padx=20, pady=2)

        imgs = tk.Frame(f, bg=BG)
        imgs.pack(pady=8)
        left = tk.Frame(imgs, bg=PANEL, padx=6, pady=6)
        left.pack(side="left", padx=8)
        tk.Label(left, text="ЕТАЛОН", bg=PANEL, fg=CYAN,
                 font=("Segoe UI", 12, "bold")).pack()
        self.ref_cv = tk.Canvas(left, width=PREVIEW_W, height=PREVIEW_H,
                                bg="#0c0720", highlightthickness=0)
        self.ref_cv.pack()
        right = tk.Frame(imgs, bg=PANEL, padx=6, pady=6)
        right.pack(side="left", padx=8)
        tk.Label(right, text="ВАШЕ ФОТО", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI", 12, "bold")).pack()
        self.work_cv = tk.Canvas(right, width=PREVIEW_W, height=PREVIEW_H,
                                 bg="#0c0720", highlightthickness=0)
        self.work_cv.pack()

        sl = tk.Frame(f, bg=PANEL, padx=14, pady=8)
        sl.pack(fill="x", padx=20, pady=6)
        self.vars = {}
        for i, (key, name, lo, hi, dflt, step, col) in enumerate(PARAMS):
            cell = tk.Frame(sl, bg=PANEL)
            cell.grid(row=i // 2, column=i % 2, sticky="we", padx=12, pady=2)
            sl.grid_columnconfigure(i % 2, weight=1)
            tk.Label(cell, text=name, bg=PANEL, fg=col, anchor="w",
                     font=("Segoe UI", 10, "bold")).pack(fill="x")
            v = tk.DoubleVar(value=dflt)
            self.vars[key] = v
            tk.Scale(cell, from_=lo, to=hi, resolution=step, orient="horizontal",
                     variable=v, command=lambda _v: self.refresh_work(),
                     bg=PANEL, fg=TEXT, troughcolor=PANEL2, highlightthickness=0,
                     activebackground=col, length=420, showvalue=True,
                     sliderrelief="flat", bd=0).pack(fill="x")

        bt = tk.Frame(f, bg=BG)
        bt.pack(pady=6)
        self.btn(bt, "↺ Скинути", self.reset_sliders, PANEL2, TEXT, 11).pack(side="left", padx=6)
        self.peek_btn = self.btn(bt, "👁 Підглянути", self.peek, CYAN, size=11)
        self.peek_btn.pack(side="left", padx=6)
        self.btn(bt, "✔ Готово", lambda: self.finish("manual"), GREEN, size=11).pack(side="left", padx=6)
        self.btn(bt, "✖ Вихід у меню", self.quit_to_menu, ACCENT, size=11).pack(side="left", padx=6)

    def start_game(self):
        if not self.custom_photo:          # без власного файлу кожен раунд — нове фото
            self.use_random_photo()
        secs, n, hide, peeks = DIFFICULTIES[self.difficulty.get()]
        self.total_secs = secs
        self.hide_after = hide
        self.peeks_left = peeks
        rng = random.Random()
        self.small_orig = fit_preview(self.full)
        # вибираємо таке спотворення, яке можна майже повністю виправити
        # (сильне «пересвічування» знищує інформацію безповоротно)
        best = None
        for _ in range(40):
            cand = make_distortion(rng, n)
            dist = apply_params(self.small_orig, cand)
            ideal = {k: (-v if k in ("bright", "temp", "tint") else 1.0 / v)
                     for k, v in cand.items()}
            q = match_percent(correct_params(dist, ideal), self.small_orig)
            if best is None or q > best[0]:
                best = (q, cand, dist)
            if q >= 99.0:
                break
        _, self.distortion, self.small_dist = best
        self.full_dist = apply_params(self.full, self.distortion)

        for k, v in DEFAULTS.items():
            self.vars[k].set(v)

        self.ref_visible = True
        self.peeking = False
        self.t_start = time.time()
        self.t_end = self.t_start + secs
        self.running = True
        self.last_match = 0.0

        self._draw_ref()
        self.refresh_work()
        self._update_peek_btn()
        self.show("game")
        self.tick()

    def current_params(self):
        return {k: float(v.get()) for k, v in self.vars.items()}

    def refresh_work(self):
        if not hasattr(self, "small_dist"):
            return
        out = correct_params(self.small_dist, self.current_params())
        self.work_out = out
        self.work_cv.delete("all")
        self.work_cv.create_image(PREVIEW_W // 2, PREVIEW_H // 2,
                                  image=self.to_tk(out, "work"))
        self.last_match = match_percent(out, self.small_orig)
        self.match_lbl.configure(
            text=f"Збіг: {self.last_match:.1f}%",
            fg=GREEN if self.last_match >= 85 else YELLOW if self.last_match >= 60 else ACCENT)
        self._draw_bar(self.match_bar, self.last_match / 100.0, GREEN)
        if self.running and self.last_match >= AUTO_WIN_MATCH:
            self.finish("perfect")

    def _draw_ref(self):
        self.ref_cv.delete("all")
        if self.ref_visible or self.peeking:
            self.ref_cv.create_image(PREVIEW_W // 2, PREVIEW_H // 2,
                                     image=self.to_tk(self.small_orig, "ref"))
        else:
            self.ref_cv.create_text(PREVIEW_W // 2, PREVIEW_H // 2,
                                    text="?\nеталон схований", fill=MUTED,
                                    font=("Segoe UI", 22, "bold"), justify="center")

    def _draw_bar(self, cv, frac, color):
        cv.update_idletasks()
        w = max(cv.winfo_width(), 10)
        cv.delete("all")
        cv.create_rectangle(0, 0, w * max(0.0, min(1.0, frac)), 20, fill=color, width=0)

    def _update_peek_btn(self):
        if self.hide_after:
            self.peek_btn.configure(text=f"👁 Підглянути ({self.peeks_left})",
                                    state="normal" if self.peeks_left > 0 else "disabled")
            self.peek_btn.pack_configure()
        else:
            self.peek_btn.configure(state="disabled", text="👁 Еталон видно")

    def peek(self):
        if not self.running or self.peeks_left <= 0 or self.ref_visible or self.peeking:
            return
        self.peeks_left -= 1
        self.peeking = True
        self._draw_ref()
        self._update_peek_btn()
        self.after(2000, self._end_peek)

    def _end_peek(self):
        self.peeking = False
        if self.running:
            self._draw_ref()

    def reset_sliders(self):
        for k, v in DEFAULTS.items():
            self.vars[k].set(v)
        self.refresh_work()

    def tick(self):
        if not self.running:
            return
        now = time.time()
        left = self.t_end - now
        elapsed = now - self.t_start
        if self.hide_after and self.ref_visible and elapsed >= self.hide_after:
            self.ref_visible = False
            self._draw_ref()
        if left <= 0:
            self.finish("timeout")
            return
        self.time_lbl.configure(text=f"⏱ {left:0.1f} с",
                                fg=ACCENT if left < 10 else YELLOW)
        self._draw_bar(self.time_bar, left / self.total_secs,
                       ACCENT if left < 10 else YELLOW)
        self.after_id = self.after(100, self.tick)

    def quit_to_menu(self):
        self.running = False
        if self.after_id:
            self.after_cancel(self.after_id)
        self._update_best()
        self.show("menu")

    # -------------------------------------------------------- результати
    def _build_result(self):
        f = self.result_fr = tk.Frame(self, bg=BG)
        self.res_title = tk.Label(f, text="", bg=BG, fg=YELLOW,
                                  font=("Segoe UI", 32, "bold"))
        self.res_title.pack(pady=(30, 4))
        self.res_score = tk.Label(f, text="", bg=BG, fg=GREEN,
                                  font=("Segoe UI", 22, "bold"))
        self.res_score.pack()
        self.res_stats = tk.Label(f, text="", bg=BG, fg=TEXT,
                                  font=("Segoe UI", 13), justify="center")
        self.res_stats.pack(pady=8)

        row = tk.Frame(f, bg=BG)
        row.pack(pady=10)
        self.res_cvs = []
        for title, col in (("Еталон", CYAN), ("Зіпсоване", ACCENT), ("Ваш результат", GREEN)):
            c = tk.Frame(row, bg=PANEL, padx=6, pady=6)
            c.pack(side="left", padx=8)
            tk.Label(c, text=title, bg=PANEL, fg=col,
                     font=("Segoe UI", 12, "bold")).pack()
            lb = tk.Label(c, bg=PANEL)
            lb.pack()
            self.res_cvs.append(lb)

        self.res_params = tk.Label(f, text="", bg=BG, fg=MUTED,
                                   font=("Consolas", 10), justify="left")
        self.res_params.pack(pady=6)

        bt = tk.Frame(f, bg=BG)
        bt.pack(pady=10)
        self.btn(bt, "💾 Зберегти результат", self.save_result, CYAN).pack(side="left", padx=6)
        self.btn(bt, "🔁 Ще раз", self.start_game, ACCENT).pack(side="left", padx=6)
        self.btn(bt, "🏠 У меню", self.quit_to_menu, PANEL2, TEXT).pack(side="left", padx=6)

    def finish(self, reason):
        if not self.running:
            return
        self.running = False
        if self.after_id:
            self.after_cancel(self.after_id)

        params = self.current_params()
        self.final_full = correct_params(self.full_dist, params)   # повна роздільність
        match = self.last_match
        left = max(0.0, self.t_end - time.time())
        time_factor = 0.5 + 0.5 * (left / self.total_secs)
        score = int(round(match * 10 * time_factor))
        if reason == "timeout":
            score = int(score * 0.8)   # штраф за вичерпаний час
        new_record = score > self.highscore
        if new_record:
            self.highscore = score
            self._save_highscore()

        titles = {"perfect": "🎉 ІДЕАЛЬНО!", "timeout": "⏰ Час вийшов!",
                  "manual": "✔ Готово!"}
        self.res_title.configure(text=titles[reason])
        self.res_score.configure(
            text=f"Очки: {score}" + ("   🏆 НОВИЙ РЕКОРД!" if new_record else ""))
        p = psnr(self.final_full, self.full)
        s = ssim_global(self.final_full, self.full)
        m = mse(self.final_full, self.full)
        self.res_stats.configure(
            text=f"Збіг: {match:.1f}%   |   PSNR: {p:.1f} дБ   |   "
                 f"SSIM: {s:.3f}   |   MSE: {m:.1f}   |   Залишок часу: {left:.1f} с")

        small_final = correct_params(self.small_dist, params)
        for lb, arr, key in zip(self.res_cvs,
                                (self.small_orig, self.small_dist, small_final),
                                ("r0", "r1", "r2")):
            im = Image.fromarray(arr)
            im.thumbnail((320, 250), Image.LANCZOS)
            lb.configure(image=self.to_tk(np.array(im), key))

        names = {k: n for k, n, *_ in PARAMS}
        lines = ["Параметр                        зіпсовано   ваше"]
        for k in DEFAULTS:
            lines.append(f"{names[k][:28]:<30}{self.distortion[k]:>9.2f}{params[k]:>9.2f}")
        self.res_params.configure(text="\n".join(lines))
        self.show("result")

    def save_result(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".png", initialfile="fixed_photo.png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if not path:
            return
        try:
            Image.fromarray(self.final_full).save(path)
            messagebox.showinfo("Збережено", f"Файл збережено:\n{path}")
        except Exception as e:
            messagebox.showerror("Помилка", str(e))


if __name__ == "__main__":
    PhotoGame().mainloop()
