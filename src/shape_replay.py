"""Replay one integer matmul across shape histories on two IREE CPU paths."""

import argparse
import hashlib
import itertools
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import iree.runtime as rt
import numpy as np
from iree.compiler.tools.binaries import find_tool

VERSION = "0.1.0"
SHAPES = {"A": (6, 17, 3), "B": (34, 3, 17)}
PAIRS = {
    "pilot": SHAPES,
    "below8": {"A": (8, 7, 8), "B": (7, 8, 7)},
    "above8": {"A": (8, 9, 8), "B": (9, 8, 9)},
}
DRIVERS = ("local-sync", "local-task")
CONTROL = "transposed/vmvx/dynamic"
SEQUENCES = ("AAA", "ABA", "ACA")


def traces(trace=None):
    """Every nonempty order-preserving deletion, shortest first."""
    words = (trace,) if trace else SEQUENCES
    return sorted(
        {
            "".join(s)
            for w in words
            for n in range(1, len(w) + 1)
            for s in itertools.combinations(w, n)
        },
        key=lambda w: (len(w), w),
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def oracle(x, y, tr):
    """Accumulate in Python integers. No NumPy arithmetic or compiler code."""
    m, k = x.shape
    n = y.shape[0 if tr else 1]
    if y.shape != ((n, k) if tr else (k, n)):
        raise ValueError("Incompatible matrix dimensions")
    result = []
    for i in range(m):
        row = []
        for j in range(n):
            total = 0
            for p in range(k):
                total += int(x[i, p]) * int(y[j, p] if tr else y[p, j])
            if abs(total) > 833:
                raise ValueError("Outside the protocol's safe arithmetic bound")
            row.append(total)
        result.append(row)
    return np.array(result, dtype=np.int32)


def cases(seed, tr, shapes=SHAPES):
    rng = np.random.Generator(np.random.PCG64(seed))
    inputs = {}
    for label, (m, k, n) in shapes.items():
        x = rng.integers(-7, 8, (m, k), dtype=np.int32)
        y = rng.integers(-7, 8, (k, n), dtype=np.int32)
        inputs[label] = (x, y.T.copy() if tr else y)
    a, b = inputs["A"], inputs["B"]
    inputs["C"] = tuple(buf.reshape(shape.shape) for buf, shape in zip(b, a))
    return {label: (x, y, oracle(x, y, tr)) for label, (x, y) in inputs.items()}


def function(name, tr, dims=None):
    m, k, n = dims or ("?", "?", "?")
    x = f"tensor<{m}x{k}xi32>"
    y = f"tensor<{n}x{k}xi32>" if tr else f"tensor<{k}x{n}xi32>"
    out = f"tensor<{m}x{n}xi32>"
    indices = ""
    extents = ""
    if dims is None:
        indices = f"""    %zero = arith.constant 0 : index
    %axis = arith.constant {0 if tr else 1} : index
    %m = tensor.dim %x, %zero : {x}
    %n = tensor.dim %y, %axis : {y}
"""
        extents = "%m, %n"
    maps = ""
    if tr:
        maps = (
            "indexing_maps = [affine_map<(i,j,k)->(i,k)>, "
            "affine_map<(i,j,k)->(j,k)>, affine_map<(i,j,k)->(i,j)>] "
        )
    return f"""  func.func @{name}(%x: {x}, %y: {y}) -> {out} {{
{indices}    %z = arith.constant 0 : i32
    %empty = tensor.empty({extents}) : {out}
    %init = linalg.fill ins(%z : i32) outs(%empty : {out}) -> {out}
    %prod = linalg.matmul {maps}ins(%x, %y : {x}, {y}) outs(%init : {out}) -> {out}
    return %prod : {out}
  }}
"""


def program(tr, mode, shapes=SHAPES):
    body = (
        function("mm", tr)
        if mode == "dynamic"
        else "".join(function("mm" + tag, tr, dims) for tag, dims in shapes.items())
    )
    return "module @probe {\n" + body + "}\n"


def difference(expected, got):
    if got.shape != expected.shape:
        return dict(kind="shape", expected=list(expected.shape), actual=list(got.shape))
    if got.dtype != expected.dtype:
        return dict(kind="dtype", expected=str(expected.dtype), actual=str(got.dtype))
    unequal = np.flatnonzero(got != expected)
    if unequal.size:
        i, j = divmod(int(unequal[0]), expected.shape[1])
        return dict(
            kind="value",
            index=[i, j],
            expected=int(expected[i, j]),
            actual=int(got[i, j]),
        )
    return None


def scope(lanes):
    backends, modes = (set(items) for items in zip(*(s.split("/") for s in lanes)))
    return (
        next(iter(backends)) + "_only" if len(backends) == 1 else "both_backends",
        next(iter(modes)) + "_only" if len(modes) == 1 else "both_modes",
    )


def fingerprint(x):
    return dict(shape=list(x.shape), dtype=str(x.dtype), sha256=digest(x.tobytes()))


def minimum(obs, prefix):
    """Shortest stable deletion preserving the terminal input and bad tensor."""
    outcome = obs[prefix][0]
    if outcome is None or any(x != outcome for x in obs[prefix]):
        return None
    return next(
        s
        for s in traces(prefix)
        if s.endswith(prefix[-1]) and all(x == outcome for x in obs[s])
    )


def history(obs, prefix):
    if len(set(obs[prefix])) > 1 or len(set(obs[prefix[-1]])) > 1:
        return "unstable"
    if len(prefix) == 1:
        return "fails_alone"
    if obs[prefix[-1]][0] is not None:
        return "also_fails_alone"
    if prefix == "ABA" and all(
        p in obs and not any(obs[p])
        for p in ("B", "C", "AA", "BA", "AB", "AC", "CA", "AAA", "ACA")
    ):
        return "shape_excursion_only"
    return "history_only"


def driver_configs():
    available = set(rt.query_available_drivers())
    configs = {}
    for driver in DRIVERS:
        if driver not in available:
            raise RuntimeError(f"Missing CPU driver: {driver}")
        cfg = rt.Config(driver_name=driver)
        actual = repr(cfg.device)
        if actual != driver:
            raise RuntimeError(f"Expected {driver}, got {actual}")
        configs[driver] = cfg
    return configs


def paired_inputs(x, y):
    pairs = [(x.copy(), y.copy()) for _ in DRIVERS]
    if any(a.tobytes() != b.tobytes() for a, b in zip(*pairs, strict=True)):
        raise RuntimeError("Unmatched driver inputs")
    return pairs


def record(report, obs, errors, word, i, trial, ref, got, changed):
    diff = difference(ref, got)
    prefix = word[: i + 1]
    obs[prefix].append(
        None if not diff else json.dumps(fingerprint(got), sort_keys=True)
    )
    if diff:
        report["mismatches"] += 1
        errors.setdefault(prefix, []).append(
            dict(
                trace=word,
                pass_number=trial + 1,
                position=i + 1,
                injected=changed,
                first_difference=diff,
                observed=fingerprint(got),
            )
        )


def run_lane(r, cfg, lane, payload, samples, inject):
    """Run the same calls sequentially with one fresh context per driver and trace."""
    words = r["traces"]
    results = {d: ({s: [] for s in words}, {}) for d in DRIVERS}
    stats = dict(
        pairs=0, elements_per_driver=0, raw_differences=0, observed_differences=0
    )
    for trial, order in enumerate((words, words[::-1])):
        drivers = DRIVERS if trial == 0 else DRIVERS[::-1]
        for word in order:
            modules = {}
            for d in drivers:
                r.update(
                    stage="load", active_driver=d, trace=word, pass_number=trial + 1
                )
                vm = rt.VmModule.copy_buffer(cfg[d].vm_instance, payload)
                modules[d] = rt.load_vm_module(vm, cfg[d])
                r["drivers"][d]["contexts"] += 1
            seen = []
            for i, label in enumerate(word):
                r.update(stage="inputs", position=i + 1)
                x, y, ref = samples[label]
                fn = (
                    "mm"
                    if lane.endswith("/dynamic")
                    else ("mmB" if label == "B" else "mmA")
                )
                outputs = {}
                for d, inputs in zip(drivers, paired_inputs(x, y), strict=True):
                    r.update(stage="invoke", active_driver=d)
                    outputs[d] = modules[d][fn](*inputs).to_host().copy()
                    r["drivers"][d]["calls"] += 1
                r["stage"] = "compare"
                left, right = (outputs[d] for d in DRIVERS)
                stats["pairs"] += 1
                stats["elements_per_driver"] += ref.size
                stats["raw_differences"] += int(difference(left, right) is not None)
                for d, got in outputs.items():
                    report = r["drivers"][d]
                    raw = difference(ref, got)
                    report["raw_mismatches"] += int(raw is not None)
                    changed = bool(
                        inject
                        and d == "local-task"
                        and lane == CONTROL
                        and not raw
                        and ref.shape in seen
                        and seen[-1] != ref.shape
                    )
                    if changed:
                        got[0, 0] += 1
                        report["injections"] += 1
                    record(report, *results[d], word, i, trial, ref, got, changed)
                stats["observed_differences"] += int(
                    difference(left, right) is not None
                )
                seen.append(ref.shape)
    for name in ["active_driver", "trace", "pass_number", "position"]:
        r.pop(name, None)
    return results, stats


def contrasts(results):
    """Pair by trace, invocation and pass. Equal paths can both be wrong."""
    counts = {}
    for label, pairs in [
        (
            "same_backend_dynamic_vs_static",
            [(t + "/dynamic", t + "/static") for t in ("llvm-cpu", "vmvx")],
        ),
        (
            "same_mode_backend_vs_backend",
            [("llvm-cpu/" + m, "vmvx/" + m) for m in ("dynamic", "static")],
        ),
    ]:
        row = counts[label] = dict(equal=0, different=0)
        for left, right in pairs:
            for prefix, values in results[left][0].items():
                for a, b in zip(values, results[right][0][prefix], strict=True):
                    row["equal" if a == b else "different"] += 1
    for other in ("A", "AAA", "ACA"):
        for obs, _ in results.values():
            if "ABA" not in obs or other not in obs:
                continue
            row = counts.setdefault(
                "ABA_vs_" + other, dict(equal=0, different=0, unstable=0)
            )
            x, y = set(obs["ABA"]), set(obs[other])
            if len(x) != 1 or len(y) != 1:
                row["unstable"] += 1
            else:
                row["equal" if x == y else "different"] += 1
    return counts


def analyze(report, layout, results, args, case):
    report["contrasts"][f"{case}/{layout}"] = contrasts(results)
    for prefix in report["traces"]:
        failed = [key for key, (_, errs) in results.items() if prefix in errs]
        if not failed:
            continue
        backend, mode = scope(failed)
        group = dict(
            case=case,
            layout=layout,
            prefix=prefix,
            backend_scope=backend,
            mode_scope=mode,
            lanes={},
        )
        for key in failed:
            obs, errors = results[key]
            witness = minimum(obs, prefix)
            cmd = f"shape-replay replay --case {case} --seed {args.seed}"
            if args.mutant and any(e["injected"] for e in errors[prefix]):
                cmd += " --host-control"
            if witness:
                cmd += " --trace " + witness
            elif args.trace:
                cmd += " --trace " + args.trace
            group["lanes"][key] = dict(
                history=history(obs, prefix),
                shortest_observed=witness,
                replay=cmd + " --out repro.json",
                events=errors[prefix],
                mlir=program(layout == "transposed", key.split("/")[1], PAIRS[case]),
            )
        report["findings"].append(group)


def execute(args, r):
    r["stage"] = "environment"
    compiler = find_tool("iree-compile")
    r["compiler"] = (
        subprocess.check_output([compiler, "--version"], text=True).strip().splitlines()
    )
    r["stage"] = "drivers"
    configs = driver_configs()
    for d, cfg in configs.items():
        r["drivers"][d] = dict(
            registered=True,
            device_id=repr(cfg.device),
            calls=0,
            contexts=0,
            raw_mismatches=0,
            mismatches=0,
            injections=0,
            traces=r["traces"],
            contrasts={},
            findings=[],
        )
    cache = {}
    for case in [args.case] if args.case else PAIRS:
        dims = PAIRS[case]
        r["active_case"] = case
        for tr, layout in enumerate(("ordinary", "transposed")):
            r["stage"] = "inputs"
            samples = cases(args.seed, bool(tr), dims)
            label = f"{case}/{layout}"
            data = r["data"][label] = {
                tag: dict(
                    lhs=fingerprint(x), rhs=fingerprint(y), expected=fingerprint(ref)
                )
                for tag, (x, y, ref) in samples.items()
            }
            for field in ("lhs", "rhs"):
                if (
                    data["B"][field]["sha256"] != data["C"][field]["sha256"]
                    or data["C"][field]["shape"] != data["A"][field]["shape"]
                ):
                    raise RuntimeError("Unmatched middle control")
            results = {d: {} for d in DRIVERS}
            for target, mode in itertools.product(
                ("llvm-cpu", "vmvx"), ("dynamic", "static")
            ):
                key = f"{target}/{mode}"
                lane = f"{layout}/{key}"
                r["active_lane"] = lane
                source = program(bool(tr), mode, dims).encode()
                flags = [f"--iree-hal-target-backends={target}"]
                if target == "llvm-cpu":
                    flags.append("--iree-llvmcpu-target-cpu=generic")
                r["stage"] = "compile"
                spec = (target, source)
                if spec not in cache:
                    cache[spec] = subprocess.run(
                        [compiler, "-", *flags, "-o", "-"],
                        input=source,
                        capture_output=True,
                        check=True,
                        timeout=60,
                    ).stdout
                payload = cache[spec]
                outcome, stats = run_lane(
                    r, configs, lane, payload, samples, args.mutant
                )
                r["modules"][f"{case}/{lane}"] = dict(
                    flags=flags,
                    mlir_sha256=digest(source),
                    vmfb_sha256=digest(payload),
                    **stats,
                )
                for d in DRIVERS:
                    results[d][key] = outcome[d]
            r["stage"] = "analyze"
            for d in DRIVERS:
                analyze(r["drivers"][d], layout, results[d], args, case)
    del r["active_lane"], r["active_case"]
    r["compilations"] = len(cache)
    for k in (
        "pairs",
        "raw_differences",
        "observed_differences",
        "elements_per_driver",
    ):
        r[k] = sum(s[k] for s in r["modules"].values())
    for k in ("calls", "contexts", "mismatches", "raw_mismatches", "injections"):
        r[k] = sum(s[k] for s in r["drivers"].values())
    if args.mutant and not r["raw_mismatches"] and r["injections"] != 2:
        raise RuntimeError("The intended control events were not both injected")
    if any(s["calls"] != r["pairs"] for s in r["drivers"].values()):
        raise RuntimeError("Incomplete driver pairs")
    r["stage"] = "complete"
    r["status"] = "mismatch" if r["mismatches"] or r["raw_differences"] else "pass"


def parse_args(argv):
    p = argparse.ArgumentParser(
        prog="shape-replay", description=__doc__, allow_abbrev=False
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    commands = p.add_subparsers(dest="command", required=True)
    for name, desc in (
        ("smoke", "Run all pilot traces on both drivers."),
        ("full", "Run all three shape pairs for one seed."),
        ("control", "Inject a host-copy error after raw checks (expected exit 1)."),
        ("replay", "Recheck one case, optionally with only a trace and its deletions."),
    ):
        cmd = commands.add_parser(name, description=desc, help=desc, allow_abbrev=False)
        cmd.set_defaults(
            seed=17,
            case="pilot" if name != "full" else None,
            trace=None,
            mutant=name == "control",
        )
        cmd.add_argument("--out", type=Path, help="new JSON file (never overwritten)")
        if name in ("replay", "full"):
            cmd.add_argument(
                "--seed",
                type=int,
                default=17,
                help="unsigned 32-bit integer (default 17)",
            )
        if name == "replay":
            cmd.add_argument(
                "--case", required=True, choices=list(PAIRS), help="shape pair"
            )
            cmd.add_argument(
                "--trace", choices=traces(), help="include all nonempty deletions"
            )
            cmd.add_argument(
                "--host-control",
                dest="mutant",
                action="store_true",
                help="change one host-copy value on ABA returns (pilot, seed 17 only)",
            )
    args = p.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        p.error("seed must be in [0, 4294967295]")
    if args.mutant and (
        args.case != "pilot" or args.seed != 17 or args.trace not in (None, "ABA")
    ):
        p.error(
            "the host-copy control requires pilot, seed 17 and either all traces or ABA"
        )
    if args.out is None:
        name = f"full-{args.seed}" if args.command == "full" else args.command
        args.out = Path(name + ".json")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.out.exists() or not args.out.parent.is_dir():
        print("Choose a new --out file in an existing directory.", file=sys.stderr)
        return 2
    r = dict(
        protocol=2,
        version=VERSION,
        command=args.command,
        run_kind="host_copy_control" if args.mutant else "unmodified",
        status="error",
        stage="setup",
        seed=args.seed,
        mutant=args.mutant,
        python=platform.python_version(),
        platform=[platform.system(), platform.machine()],
        packages={
            k: version(k) for k in ["iree-base-compiler", "iree-base-runtime", "numpy"]
        },
        script_sha256=digest(Path(__file__).read_bytes()),
        drivers={},
        driver_order=[DRIVERS, DRIVERS[::-1]],
        traces=traces(args.trace),
        passes=["forward", "reverse"],
        modules={},
        data={},
        calls=0,
        contexts=0,
        mismatches=0,
        raw_mismatches=0,
        injections=0,
    )
    try:
        execute(args, r)
    except Exception as exc:
        r["error_type"] = type(exc).__name__
        print(f"Failed during {r['stage']}: {exc}", file=sys.stderr)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            print(exc.stderr.decode(errors="replace")[:1600], file=sys.stderr)
    try:
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(r, out, indent=2, sort_keys=True)
            out.write("\n")
    except OSError as exc:
        print(f"Cannot write report: {exc}", file=sys.stderr)
        return 2
    if args.mutant:
        print("HOST-COPY POSITIVE CONTROL | raw checks precede any edit")
    if r["stage"] == "complete":
        print(
            f"{r['status'].upper()}  {r['pairs']} pairs | {r['calls']} calls | "
            f"{r['raw_mismatches']} raw oracle mismatches | {r['raw_differences']} raw driver differences | "
            f"{r['injections']} injected | {args.out}"
        )
    for d, report in r["drivers"].items():
        for f in report["findings"]:
            for lane, row in f["lanes"].items():
                diff = row["events"][0]["first_difference"]
                print(
                    f"{diff['kind']} at {diff.get('index', 'output')}: expected {diff['expected']}, got {diff['actual']}"
                )
                print(
                    f"{d}/{f['case']}/{f['layout']}/{lane}  {f['prefix']}  {row['history']}\n{row['replay']}"
                )
    return {"pass": 0, "mismatch": 1, "error": 2}[r["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
