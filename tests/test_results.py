"""Independent checks of saved evidence. Does not import the replay implementation."""

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SHAPES = {
    "pilot": ((6, 17, 3), (34, 3, 17)),
    "below8": ((8, 7, 8), (7, 8, 7)),
    "above8": ((8, 9, 8), (9, 8, 9)),
}
DRIVERS = ("local-sync", "local-task")


def read(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text())


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Results(unittest.TestCase):
    def test_design(self):
        for name in ("seed17", "seed2026", "control", "reduced"):
            r = read(name)
            self.assertEqual(
                r["script_sha256"], sha((ROOT / "src" / "shape_replay.py").read_bytes())
            )
            self.assertEqual(r["stage"], "complete")
            self.assertEqual(
                r["packages"],
                {
                    "iree-base-compiler": "3.15.0",
                    "iree-base-runtime": "3.15.0",
                    "numpy": "2.2.6",
                },
            )
            self.assertEqual(
                r["driver_order"], [list(DRIVERS), list(reversed(DRIVERS))]
            )
            self.assertEqual(r["raw_differences"], 0)
            self.assertEqual(r["raw_mismatches"], 0)
            for d in DRIVERS:
                driver = r["drivers"][d]
                self.assertEqual(driver["device_id"], d)
                self.assertTrue(driver["registered"])
                self.assertEqual(driver["calls"], r["pairs"])
                self.assertEqual(driver["contexts"] * 2, r["contexts"])
            control = name in ("control", "reduced")
            self.assertEqual(r["status"], "mismatch" if control else "pass")
            self.assertEqual(r["mutant"], control)
            self.assertEqual(r["observed_differences"], 2 * control)
            self.assertEqual(r["injections"], 2 * control)
            self.assertEqual(r["mismatches"], 2 * control)
            words = (
                "A B AA AB BA ABA"
                if name == "reduced"
                else "A B C AA AB AC BA CA AAA ABA ACA"
            )
            self.assertEqual(r["traces"], words.split())
            self.assertEqual(len(r["modules"]), 8 if control else 24)
            self.assertEqual(r["compilations"], 8 if control else 16)
            self.assertEqual(
                len({v["vmfb_sha256"] for v in r["modules"].values()}),
                r["compilations"],
            )
            self.assertEqual(r["calls"], r["pairs"] * 2)
            self.assertEqual(r["contexts"], len(r["modules"]) * len(words.split()) * 4)
            counts = {}
            for key, entry in r["modules"].items():
                case, layout, backend, mode = key.split("/")
                case_dims = SHAPES[case]
                expected = 0
                for w in words.split():
                    for letter in w:
                        m, k, n = case_dims[int(letter == "B")]
                        expected += 2 * m * n
                self.assertEqual(entry["pairs"], sum(map(len, words.split())) * 2)
                self.assertEqual(entry["elements_per_driver"], expected)
                counts[case] = counts.get(case, 0) + expected
                self.assertEqual(entry["raw_differences"], 0)
                self.assertEqual(
                    entry["observed_differences"],
                    2 * int(control and key == "pilot/transposed/vmvx/dynamic"),
                )
            self.assertEqual(r["elements_per_driver"], sum(counts.values()))
            if not control:
                self.assertEqual(
                    counts, {"pilot": 42176, "below8": 21568, "above8": 23616}
                )
                self.assertEqual((r["calls"], r["pairs"]), (2112, 1056))
                for row in r["drivers"].values():
                    self.assertEqual(row["findings"], [])
                    self.assertEqual(len(row["contrasts"]), 6)
                    for block in row["contrasts"].values():
                        for key, value in block.items():
                            self.assertEqual(value["different"], 0)
                            self.assertEqual(
                                value["equal"], 4 if key.startswith("ABA_") else 88
                            )
                            self.assertEqual(value.get("unstable", 0), 0)

    def test_oracle_with_independent_int64_matmul(self):
        for seed in (17, 2026):
            record = read(f"seed{seed}")
            self.assertEqual(record["seed"], seed)
            for case, (a, b) in SHAPES.items():
                rng = np.random.default_rng(seed)
                tensors = [
                    rng.integers(-7, 8, size=n, dtype=np.int32)
                    for n in (a[0] * a[1], a[1] * a[2], b[0] * b[1], b[1] * b[2])
                ]
                for layout in ("ordinary", "transposed"):
                    tr = layout == "transposed"
                    for tag in "ABC":
                        m, k, n = b if tag == "B" else a
                        x = tensors[0 if tag == "A" else 2].reshape(m, k)
                        raw = tensors[1 if tag == "A" else 3].reshape(
                            (a if tag == "A" else b)[1:]
                        )
                        y = raw.T.copy().reshape(n, k) if tr else raw.reshape(k, n)
                        ref = x.astype(np.int64) @ (y.T if tr else y)
                        self.assertLessEqual(int(abs(ref).max()), 833)
                        for field, arr in zip(
                            ("lhs", "rhs", "expected"), (x, y, ref.astype(np.int32))
                        ):
                            self.assertEqual(
                                record["data"][case + "/" + layout][tag][field],
                                dict(
                                    shape=list(arr.shape),
                                    dtype="int32",
                                    sha256=sha(arr.tobytes()),
                                ),
                            )

    def test_smoke_plan_and_control_label(self):
        smoke = read("smoke")
        full = read("seed17")
        self.assertEqual(smoke["status"], "pass")
        self.assertEqual(
            (smoke["pairs"], smoke["calls"], smoke["compilations"]), (352, 704, 8)
        )
        self.assertEqual(smoke["injections"], 0)
        self.assertEqual(smoke["raw_differences"], 0)
        self.assertEqual(smoke["raw_mismatches"], 0)
        for field in ("data", "modules"):
            self.assertEqual(
                smoke[field],
                {k: v for k, v in full[field].items() if k.startswith("pilot/")},
            )
        for name in ("smoke", "seed17", "seed2026", "control", "reduced"):
            r = read(name)
            self.assertEqual(r["version"], "0.1.0")
            self.assertEqual(
                r["script_sha256"], sha((ROOT / "src" / "shape_replay.py").read_bytes())
            )
            self.assertEqual(
                r["run_kind"],
                "host_copy_control" if name in ("control", "reduced") else "unmodified",
            )

    def test_control_witness(self):
        base = read("seed17")
        for name in ("control", "reduced"):
            r = read(name)
            for key, item in r["data"].items():
                self.assertEqual(item, base["data"][key])
            for key, item in r["modules"].items():
                self.assertEqual(
                    item["vmfb_sha256"], base["modules"][key]["vmfb_sha256"]
                )
            self.assertEqual(r["drivers"]["local-sync"]["findings"], [])
            (finding,) = r["drivers"]["local-task"]["findings"]
            self.assertEqual(
                (finding["case"], finding["layout"], finding["prefix"]),
                ("pilot", "transposed", "ABA"),
            )
            self.assertEqual(list(finding["lanes"]), ["vmvx/dynamic"])
            lane = finding["lanes"]["vmvx/dynamic"]
            self.assertEqual(lane["shortest_observed"], "ABA")
            self.assertEqual(
                lane["replay"],
                "shape-replay replay --case pilot --seed 17 --host-control --trace ABA --out repro.json",
            )
            self.assertEqual(
                lane["history"],
                "shape_excursion_only" if name == "control" else "history_only",
            )
            self.assertEqual([e["pass_number"] for e in lane["events"]], [1, 2])
            for event in lane["events"]:
                self.assertTrue(event["injected"])
                self.assertEqual(event["position"], 3)
                self.assertEqual(
                    event["first_difference"],
                    dict(index=[0, 0], expected=117, actual=118, kind="value"),
                )
