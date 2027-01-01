"""Checks for the private replay experiment."""

import unittest

import numpy as np

import shape_replay as r


class TestPlan(unittest.TestCase):
    def test_deletion_controls(self):
        self.assertEqual(r.traces("ABA"), ["A", "B", "AA", "AB", "BA", "ABA"])
        self.assertEqual(len(r.traces()), 11)
        self.assertEqual(sum(map(len, r.traces())), 22)

    def test_oracle(self):
        lhs = np.array([[1, -2], [3, 4]], dtype=np.int32)
        rhs = np.array([[5, 6, 7], [-8, -9, -1]], dtype=np.int32)
        ans = [[21, 24, 9], [-17, -18, 17]]
        for tr in (False, True):
            y = r.oracle(lhs, rhs.T if tr else rhs, tr)
            self.assertEqual(y.tolist(), ans)
            self.assertEqual(y.dtype, np.int32)

    def test_payloads_and_all_oracles(self):
        for seed in (17, 2026):
            plain, trans = (r.cases(seed, tr) for tr in (False, True))
            for t, samples in enumerate((plain, trans)):
                for i in (0, 1):
                    self.assertEqual(
                        samples["B"][i].tobytes(), samples["C"][i].tobytes()
                    )
                    self.assertEqual(samples["A"][i].shape, samples["C"][i].shape)
                    self.assertNotEqual(
                        samples["A"][i].tobytes(), samples["C"][i].tobytes()
                    )
                for key, (x, y, ref) in samples.items():
                    self.assertTrue(x.flags.c_contiguous and y.flags.c_contiguous)
                    self.assertEqual(ref.shape, (34, 17) if key == "B" else (6, 3))
                    np.testing.assert_array_equal(
                        ref, x.astype(np.int64) @ (y.T if t else y)
                    )
            for key in "AB":
                np.testing.assert_array_equal(plain[key][2], trans[key][2])

    def test_shape_dtype_and_value(self):
        x = np.array([[1, 2]], dtype=np.int32)
        self.assertIsNone(r.difference(x, x))
        self.assertEqual(r.difference(x, x.T)["kind"], "shape")
        self.assertEqual(r.difference(x, x.astype(np.int64))["kind"], "dtype")
        y = x.copy()
        y[0, 1] += 1
        self.assertEqual(
            r.difference(x, y), dict(kind="value", index=[0, 1], expected=2, actual=3)
        )

    def test_shared_and_backend_specific(self):
        self.assertEqual(r.scope(["vmvx/dynamic"]), ("vmvx_only", "dynamic_only"))
        self.assertEqual(
            r.scope(["vmvx/dynamic", "llvm-cpu/dynamic"]),
            ("both_backends", "dynamic_only"),
        )
        self.assertEqual(
            r.scope(["llvm-cpu/static", "llvm-cpu/dynamic"]),
            ("llvm-cpu_only", "both_modes"),
        )


class TestDiagnosis(unittest.TestCase):
    def test_minimum_and_instability(self):
        obs = {s: [None, None] for s in r.traces("ABA")}
        obs["ABA"] = ["bad", "bad"]
        self.assertEqual(r.minimum(obs, "ABA"), "ABA")
        obs["BA"] = ["bad", "bad"]
        self.assertEqual(r.minimum(obs, "ABA"), "BA")
        obs["A"] = ["bad", "bad"]
        self.assertEqual(r.minimum(obs, "ABA"), "A")
        obs["ABA"] = [None, "bad"]
        self.assertIsNone(r.minimum(obs, "ABA"))
        obs["ABA"] = [None, None]
        self.assertIsNone(r.minimum(obs, "ABA"))

    def test_matching_control_required(self):
        obs = {s: [None, None] for s in r.traces()}
        obs["ABA"] = ["bad", "bad"]
        self.assertEqual(r.history(obs, "ABA"), "shape_excursion_only")
        obs["ACA"] = ["bad", "bad"]
        self.assertEqual(r.history(obs, "ABA"), "history_only")
        obs["A"] = ["bad", "bad"]
        self.assertEqual(r.history(obs, "ABA"), "also_fails_alone")
        obs["ABA"] = [None, "bad"]
        self.assertEqual(r.history(obs, "ABA"), "unstable")
        partial = {s: [None, None] for s in r.traces("ABA")}
        partial["ABA"] = ["bad", "bad"]
        self.assertEqual(r.history(partial, "ABA"), "history_only")


class TestContrasts(unittest.TestCase):
    def test_paired_comparisons(self):
        obs = {s: [None, None] for s in r.traces()}
        keys = ["vmvx/dynamic", "llvm-cpu/dynamic", "vmvx/static", "llvm-cpu/static"]
        lanes = {k: (dict(obs), {}) for k in keys}
        lanes["vmvx/dynamic"][0]["ABA"] = ["bad", "bad"]
        pairs = r.contrasts(lanes)
        self.assertEqual(
            pairs["same_backend_dynamic_vs_static"], dict(equal=42, different=2)
        )
        self.assertEqual(
            pairs["same_mode_backend_vs_backend"], dict(equal=42, different=2)
        )
        self.assertEqual(pairs["ABA_vs_ACA"], dict(equal=3, different=1, unstable=0))
        lanes["vmvx/dynamic"][0]["ABA"] = ["bad", None]
        self.assertEqual(r.contrasts(lanes)["ABA_vs_A"]["unstable"], 1)
        for key in keys:
            lanes[key][0]["ABA"] = ["bad", "bad"]
        self.assertEqual(
            r.contrasts(lanes)["same_mode_backend_vs_backend"]["different"], 0
        )
        self.assertEqual(r.contrasts(lanes)["ABA_vs_A"]["different"], 4)


class TestCli(unittest.TestCase):
    def test_argument_and_error_semantics(self):
        import contextlib
        import io
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        with (
            TemporaryDirectory() as tmp,
            contextlib.redirect_stderr(io.StringIO()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            f = Path(tmp) / "result.json"
            for args in [
                ["replay", "--trace", "XYZ"],
                ["full", "--seed", "-1"],
                ["replay", "--case", "pilot", "--host-control", "--trace", "AA"],
            ]:
                with self.assertRaises(SystemExit) as err:
                    r.main(args + ["--out", str(f)])
                self.assertEqual(err.exception.code, 2)
                self.assertFalse(f.exists())
            with patch.object(
                r, "find_tool", side_effect=FileNotFoundError("compiler")
            ):
                self.assertEqual(r.main(["smoke", "--out", str(f)]), 2)
            saved = f.read_bytes()
            result = json.loads(saved)
            self.assertEqual(
                (result["status"], result["stage"], result["calls"]),
                ("error", "environment", 0),
            )
            self.assertEqual(r.main(["smoke", "--out", str(f)]), 2)
            self.assertEqual(f.read_bytes(), saved)

    def test_modes(self):
        for argv, spec in [
            (["smoke"], ("pilot", 17, None, False)),
            (["full", "--seed", "2026"], (None, 2026, None, False)),
            (["control"], ("pilot", 17, None, True)),
            (
                ["replay", "--case", "above8", "--trace", "BA"],
                ("above8", 17, "BA", False),
            ),
            (
                ["replay", "--case", "pilot", "--trace", "ABA", "--host-control"],
                ("pilot", 17, "ABA", True),
            ),
        ]:
            args = r.parse_args(argv)
            self.assertEqual((args.case, args.seed, args.trace, args.mutant), spec)

    def test_control_is_explicit(self):
        import contextlib
        import io

        for args in (
            [],
            ["full", "--host-control"],
            ["smoke", "--host-control"],
            ["replay", "--case", "below8", "--host-control"],
            ["replay", "--case", "pilot", "--seed", "2", "--host-control"],
            ["replay", "--case", "pilot", "--trace", "AA", "--host-control"],
        ):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as err,
            ):
                r.parse_args(args)
            self.assertEqual(err.exception.code, 2)
