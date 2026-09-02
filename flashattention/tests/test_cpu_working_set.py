"""Check the tutorial's original CPU byte-budget example and edge cases."""

import unittest
from examples.cpu_working_set import estimate_bytes


class WorkingSetTests(unittest.TestCase):
    def test_documented_byte_budgets(self):
        fp32 = estimate_bytes()
        self.assertEqual(fp32["full_S"], 64 * 2**20)
        self.assertEqual(fp32["full_S_and_P"], 128 * 2**20)
        self.assertEqual(fp32["full_QKVO"], 8 * 2**20)
        self.assertEqual(fp32["tile_total"], 160 * 2**10)
        self.assertEqual(fp32["tile_m_l"], 512)
        self.assertEqual(fp32["tile_objects"]["Q tile"], 32 * 2**10)
        self.assertEqual(fp32["tile_objects"]["Score tile"], 16 * 2**10)
        fp64 = estimate_bytes(itemsize=8)
        for key in ("full_S", "full_S_and_P", "full_QKVO", "tile_total", "tile_m_l"):
            self.assertEqual(fp64[key], 2 * fp32[key])

    def test_small_shapes_and_invalid_inputs(self):
        sizes = estimate_bytes(n=3, d=2, br=64, bc=2)
        self.assertEqual(sizes["tile_total"], (6 + 4 + 4 + 6 + 6 + 6) * 4)
        for keyword in ("n", "d", "br", "bc", "itemsize"):
            for value in (0, -1, 1.5, True):
                with self.subTest(keyword=keyword, value=value):
                    with self.assertRaises(ValueError):
                        estimate_bytes(**{keyword: value})


if __name__ == "__main__":
    unittest.main()
