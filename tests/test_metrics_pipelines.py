"""Автотести метрик, пайплайнів, обробки крайніх випадків і запису CSV/JSON."""
import csv
import json
import math
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from photo_repair import methods
from photo_repair.imageio_utils import ImageLoadError, load_image, save_image
from photo_repair.metrics import mse, psnr, ssim
from photo_repair.noise import add_salt_pepper
from photo_repair.pipelines import run_pipeline, validate_pipeline
from photo_repair.runner import load_config, run_batch

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "config.json")


class TestMetrics(unittest.TestCase):
    """MSE, PSNR, SSIM на малих масивах."""

    def test_mse_and_psnr_by_hand(self):
        a = np.zeros((2, 2), np.uint8)
        b = np.full((2, 2), 2, np.uint8)
        self.assertEqual(mse(a, b), 4.0)
        self.assertAlmostEqual(psnr(a, b), 10 * math.log10(255 ** 2 / 4.0))

    def test_identical_images(self):
        a = np.random.default_rng(1).integers(0, 256, (10, 10), dtype=np.uint8)
        self.assertEqual(mse(a, a), 0.0)
        self.assertEqual(psnr(a, a), 99.0)
        self.assertAlmostEqual(ssim(a, a), 1.0, places=9)

    def test_ssim_drops_for_different_images(self):
        a = np.random.default_rng(2).integers(0, 256, (12, 12), dtype=np.uint8)
        self.assertLess(ssim(a, 255 - a), 0.5)

    def test_ssim_small_image_global_fallback(self):
        a = np.array([[0, 255], [255, 0]], np.uint8)
        self.assertAlmostEqual(ssim(a, a), 1.0, places=9)

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            mse(np.zeros((2, 2), np.uint8), np.zeros((3, 3), np.uint8))


class TestPipelines(unittest.TestCase):
    """Валідація та виконання пайплайнів."""

    def setUp(self):
        self.config = load_config(CONFIG_PATH)

    def test_config_pipelines_valid(self):
        self.assertEqual(set(self.config["pipelines"]), {"1", "2"})

    def test_too_few_stages(self):
        with self.assertRaises(ValueError):
            validate_pipeline([{"method": "median_filter"}, {"method": "otsu_segment"}])

    def test_same_category_rejected(self):
        stages = [{"method": "dilate"}, {"method": "erode"}, {"method": "closing"}]
        with self.assertRaises(ValueError):
            validate_pipeline(stages)

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            validate_pipeline([{"method": "x"}, {"method": "y"}, {"method": "z"}])

    def test_bad_params(self):
        stages = [{"method": "median_filter", "params": {"bogus": 1}},
                  {"method": "hist_equalize"}, {"method": "otsu_segment"}]
        with self.assertRaises(ValueError):
            run_pipeline(np.zeros((5, 5, 3), np.uint8), stages)

    def test_pipelines_run_on_5x5(self):
        img = np.random.default_rng(3).integers(0, 256, (5, 5, 3), dtype=np.uint8)
        for spec in self.config["pipelines"].values():
            results = run_pipeline(img, spec["stages"])
            self.assertEqual(len(results), 3)
            self.assertEqual(results[-1][2].shape[:2], (5, 5))

    def test_pipeline1_output_is_binary(self):
        img = np.random.default_rng(4).integers(0, 256, (16, 16, 3), dtype=np.uint8)
        out = run_pipeline(img, self.config["pipelines"]["1"]["stages"])[-1][2]
        self.assertTrue(set(np.unique(out)).issubset({0, 255}))

    def test_median_improves_psnr_on_salt_pepper(self):
        yy, xx = np.mgrid[0:40, 0:40]
        clean = ((xx + yy) * 3).astype(np.uint8)
        noisy = add_salt_pepper(clean, 0.05, seed=7)
        self.assertGreater(psnr(clean, methods.median_filter(noisy, 3)),
                           psnr(clean, noisy))


class TestEdgeCasesAndOutputs(unittest.TestCase):
    """Некоректні файли, дрібні й монохромні зображення, CSV/JSON."""

    def test_empty_and_corrupted_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = os.path.join(tmp, "empty.png")
            open(empty, "wb").close()
            broken = os.path.join(tmp, "broken.jpg")
            with open(broken, "wb") as handle:
                handle.write(b"not an image")
            for path in (empty, broken, os.path.join(tmp, "missing.png")):
                with self.assertRaises(ImageLoadError):
                    load_image(path)

    def test_monochrome_and_tiny_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            Image.fromarray(np.full((20, 30), 120, np.uint8)).save(os.path.join(tmp, "g.png"))
            save_image(os.path.join(tmp, "pixel.png"), np.full((1, 1, 3), 9, np.uint8))
            config = load_config(CONFIG_PATH)
            result = run_batch(config, tmp, os.path.join(tmp, "out"), log=lambda _m: None)
            self.assertEqual(result["processed"], 2)
            self.assertEqual(result["skipped"], [])

    def test_batch_skips_bad_files_and_writes_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "data")
            os.makedirs(data)
            save_image(os.path.join(data, "ok.png"),
                       np.random.default_rng(5).integers(0, 256, (24, 24, 3), dtype=np.uint8))
            with open(os.path.join(data, "bad.png"), "wb") as handle:
                handle.write(b"garbage")
            out = os.path.join(tmp, "out")
            config = load_config(CONFIG_PATH)
            result = run_batch(config, data, out, log=lambda _m: None)
            self.assertEqual(result["processed"], 1)
            self.assertEqual(len(result["skipped"]), 1)
            with open(os.path.join(out, "metrics.csv"), encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            # 3 сценарії x (1 вхід + 2 пайплайни x 3 стадії) = 21 рядок
            self.assertEqual(len(rows), 21)
            with open(os.path.join(out, "metrics.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["processed"], 1)
            stage_file = os.path.join(out, "clean", "ok_png", "pipeline_1", "03_otsu_segment.png")
            self.assertTrue(os.path.exists(stage_file))

    def test_empty_folder_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                run_batch(load_config(CONFIG_PATH), tmp, os.path.join(tmp, "o"),
                          log=lambda _m: None)


if __name__ == "__main__":
    unittest.main()
