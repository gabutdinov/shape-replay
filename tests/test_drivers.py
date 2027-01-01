"""Pairing invariants for the bounded driver experiment."""

import unittest
from unittest.mock import patch
import numpy as np
import shape_replay as r


class PairTests(unittest.TestCase):
    def test_fail_closed(self):
        with patch.object(r.rt, "query_available_drivers", return_value=["local-sync"]):
            with self.assertRaisesRegex(RuntimeError, "local-task"):
                r.driver_configs()
        with (
            patch.object(
                r.rt,
                "query_available_drivers",
                return_value=["local-sync", "local-task"],
            ),
            patch.object(r.rt, "Config") as config,
        ):
            config.return_value.device = type(
                "Fake", (), {"__repr__": lambda self: "local-sync"}
            )()
            with self.assertRaisesRegex(RuntimeError, "local-task"):
                r.driver_configs()

    def test_dimensions_and_oracles(self):
        self.assertEqual(set(r.PAIRS), {"pilot", "below8", "above8"})
        for dims in r.PAIRS.values():
            for seed in (17, 2026):
                for tr in (True, False):
                    inputs = r.cases(seed, tr, dims)
                    for i in (0, 1):
                        self.assertEqual(
                            inputs["B"][i].tobytes(), inputs["C"][i].tobytes()
                        )
                        self.assertEqual(inputs["A"][i].shape, inputs["C"][i].shape)
                        self.assertNotEqual(inputs["B"][i].shape, inputs["C"][i].shape)
                    for x, y, z in inputs.values():
                        np.testing.assert_array_equal(
                            x.astype(np.int64) @ (y.T if tr else y), z
                        )

    def test_input_copies(self):
        x, y, _ = r.cases(17, False)["A"]
        p, q = r.paired_inputs(x, y)
        for i in range(2):
            self.assertFalse(np.shares_memory(p[i], q[i]))
            self.assertEqual(p[i].tobytes(), q[i].tobytes())
            self.assertTrue(p[i].flags.c_contiguous)
