import unittest
from forgetune.evaluation.bootstrap import paired_bootstrap

class BootstrapTests(unittest.TestCase):
    def test_constant_difference_and_reproducibility(self):
        result = paired_bootstrap([0, 1, 2], [2, 3, 4], samples=100)
        self.assertEqual(result["mean_difference"], 2)
        self.assertEqual((result["lower"], result["upper"]), (2, 2))
        self.assertEqual(result, paired_bootstrap([0, 1, 2], [2, 3, 4], samples=100))
        with self.assertRaises(ValueError):
            paired_bootstrap([1], [1, 2])
