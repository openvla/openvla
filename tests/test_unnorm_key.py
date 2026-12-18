import unittest

from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction


class TestUnnormKey(unittest.TestCase):
    def test_single_dataset_default(self):
        self.assertEqual(OpenVLAForActionPrediction._check_unnorm_key({"a": {}}, None), "a")

    def test_multiple_datasets_require_an_explicit_key(self):
        for keys in (("a", "b"), ("b", "a")):
            with self.subTest(keys=keys):
                stats = {key: {} for key in keys}
                with self.assertRaises(ValueError):
                    OpenVLAForActionPrediction._check_unnorm_key(stats, None)
                self.assertEqual(OpenVLAForActionPrediction._check_unnorm_key(stats, keys[1]), keys[1])

    def test_unknown_key(self):
        with self.assertRaises(ValueError):
            OpenVLAForActionPrediction._check_unnorm_key({"a": {}}, "missing")
