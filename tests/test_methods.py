"""Автотести методів на малих масивах (3x3, 5x5) з вручну обчисленими очікуваннями."""
import unittest

import numpy as np

from photo_repair import methods
from photo_repair.noise import add_gaussian_noise, add_salt_pepper


def arr(rows):
    """Допоміжна функція: список списків -> uint8-масив."""
    return np.array(rows, dtype=np.uint8)


class TestMethods(unittest.TestCase):
    """Перевірка кожного методу."""

    def test_to_gray(self):
        img = arr([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]])
        # 0.299*255=76.2 -> 76; 0.587*255=149.7 -> 150; 0.114*255=29.1 -> 29
        np.testing.assert_array_equal(methods.to_gray(img), arr([[76, 150, 29]]))

    def test_median_removes_outlier(self):
        img = arr([[10, 10, 10], [10, 200, 10], [10, 10, 10]])
        np.testing.assert_array_equal(methods.median_filter(img, 3),
                                      np.full((3, 3), 10, np.uint8))

    def test_median_even_size_rejected(self):
        with self.assertRaises(ValueError):
            methods.median_filter(arr([[1, 2], [3, 4]]), 2)

    def test_hist_equalize(self):
        img = arr([[10, 10, 10], [20, 20, 20], [30, 30, 30]])
        # cdf = 3,6,9; (cdf-3)/(9-3)*255 = 0, 127.5 -> 128, 255
        expected = arr([[0, 0, 0], [128, 128, 128], [255, 255, 255]])
        np.testing.assert_array_equal(methods.hist_equalize(img), expected)

    def test_hist_equalize_constant_image(self):
        img = np.full((3, 3), 77, np.uint8)
        np.testing.assert_array_equal(methods.hist_equalize(img), img)

    def test_otsu(self):
        img = arr([[50, 50, 200], [50, 50, 200], [50, 200, 200]])
        self.assertEqual(methods.otsu_threshold(img), 50)
        expected = arr([[0, 0, 255], [0, 0, 255], [0, 255, 255]])
        np.testing.assert_array_equal(methods.otsu_segment(img), expected)

    def test_gray_world(self):
        img = np.zeros((2, 2, 3), np.uint8)
        img[..., 0], img[..., 1], img[..., 2] = 100, 50, 150
        np.testing.assert_array_equal(methods.gray_world(img),
                                      np.full((2, 2, 3), 100, np.uint8))

    def test_sobel_vertical_edge(self):
        img = arr([[0, 0, 255]] * 3)
        expected = arr([[0, 255, 255]] * 3)
        np.testing.assert_array_equal(methods.sobel_edges(img), expected)

    def test_sobel_flat_image_is_zero(self):
        img = np.full((5, 5), 90, np.uint8)
        self.assertEqual(int(methods.sobel_edges(img).max()), 0)

    def test_dilate_single_pixel(self):
        img = np.zeros((5, 5), np.uint8)
        img[2, 2] = 255
        expected = np.zeros((5, 5), np.uint8)
        expected[1:4, 1:4] = 255
        np.testing.assert_array_equal(methods.dilate(img, 3), expected)

    def test_erode_hole_grows(self):
        img = np.full((5, 5), 255, np.uint8)
        img[2, 2] = 0
        expected = np.full((5, 5), 255, np.uint8)
        expected[1:4, 1:4] = 0
        np.testing.assert_array_equal(methods.erode(img, 3), expected)

    def test_closing_fills_hole(self):
        img = np.full((5, 5), 255, np.uint8)
        img[2, 2] = 0
        np.testing.assert_array_equal(methods.closing(img, 3),
                                      np.full((5, 5), 255, np.uint8))

    def test_opening_removes_dot(self):
        img = np.zeros((5, 5), np.uint8)
        img[2, 2] = 255
        np.testing.assert_array_equal(methods.opening(img, 3),
                                      np.zeros((5, 5), np.uint8))

    def test_color_input_shapes_preserved(self):
        img = np.random.default_rng(0).integers(0, 256, (6, 7, 3), dtype=np.uint8)
        for func in (methods.median_filter, methods.hist_equalize,
                     methods.gray_world, methods.closing):
            self.assertEqual(func(img).shape, img.shape)
        self.assertEqual(methods.sobel_edges(img).shape, (6, 7))
        self.assertEqual(methods.otsu_segment(img).shape, (6, 7))


class TestNoise(unittest.TestCase):
    """Перевірка відтворюваності шуму."""

    def test_same_seed_same_result(self):
        img = np.full((8, 8), 100, np.uint8)
        np.testing.assert_array_equal(add_gaussian_noise(img, 10, seed=1),
                                      add_gaussian_noise(img, 10, seed=1))
        np.testing.assert_array_equal(add_salt_pepper(img, 0.2, seed=1),
                                      add_salt_pepper(img, 0.2, seed=1))

    def test_zero_amount_keeps_image(self):
        img = np.full((4, 4), 5, np.uint8)
        np.testing.assert_array_equal(add_salt_pepper(img, 0.0), img)

    def test_bad_amount(self):
        with self.assertRaises(ValueError):
            add_salt_pepper(np.zeros((2, 2), np.uint8), 1.5)


if __name__ == "__main__":
    unittest.main()
