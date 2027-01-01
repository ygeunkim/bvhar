"""Numerical regression for the actual pure-Python posterior record helpers."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

PATH = Path(__file__).resolve().parents[1] / "src/bvhar/utils/_misc.py"
SPEC = importlib.util.spec_from_file_location("record_misc", PATH)
MISC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MISC)


class TestParameterRoundtrip(unittest.TestCase):
    def setUp(self):
        self.record = [
            {
                "alpha_record": np.arange(2 * 12).reshape(2, 12) + 10 * chain,
                "alpha_sparse_record": np.array([[101, 102], [103, 104]]) + chain,
                "c_record": np.array([[5], [6]]) + chain,
                "c_sparse_record": np.array([[94], [95]]) + chain,
                "sigma_record": np.array([[9], [10]]) + chain,
            }
            for chain in range(2)
        ]

    def test_var_chain_keeps_exact_group_names_and_positions(self):
        stacked = MISC.concat_chain(self.record)
        recovered = MISC.concat_params(stacked, MISC.process_record(self.record))
        for key in self.record[0]:
            with self.subTest(group=key):
                self.assertEqual(len(recovered[key]), 2)
                for chain, value in enumerate(recovered[key]):
                    np.testing.assert_array_equal(value, self.record[chain][key])

    def test_vhar_chain_keeps_dense_and_sparse_separate(self):
        stacked = MISC.concat_chain(self.record, har=True)
        recovered = MISC.concat_params(stacked, MISC.process_record(self.record, har=True))
        for source, target in (
            ("alpha_record", "phi_record"),
            ("alpha_sparse_record", "phi_sparse_record"),
            ("c_record", "c_record"),
            ("c_sparse_record", "c_sparse_record"),
        ):
            with self.subTest(group=target):
                for chain, value in enumerate(recovered[target]):
                    np.testing.assert_array_equal(value, self.record[chain][source])

    def test_merged_chain_rows_preserve_order(self):
        stacked = MISC.concat_chain(self.record)
        recovered = MISC.concat_params(stacked, MISC.process_record(self.record), chain=False)
        for key in self.record[0]:
            with self.subTest(group=key):
                self.assertEqual(len(recovered[key]), 1)
                np.testing.assert_array_equal(
                    recovered[key][0], np.vstack([chain[key] for chain in self.record])
                )

    def test_nonoverlapping_group_control(self):
        rows = MISC.concat_chain(self.record)
        got = MISC.concat_params(rows, ["sigma"])["sigma_record"]
        for chain, values in enumerate(got):
            np.testing.assert_array_equal(values, self.record[chain]["sigma_record"])


if __name__ == "__main__":
    unittest.main()
