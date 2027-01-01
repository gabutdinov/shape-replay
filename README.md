# Shape Replay

**Does a matmul return the same answer after the input shape changes?** Shape Replay runs a small, fixed set of integer matrix products on two IREE CPU drivers. It compares every output with a scalar Python reference and prints a short replay command when it finds a difference.

Use it to check a CPU environment or to investigate a result that depends on the previous request. It runs offline after installation. It uses synthetic inputs and needs no GPU or model.

## Quickstart

From this source tree on Linux x86-64 with CPython 3.12, create a fresh environment. The lock pins nine runtime wheels by version and SHA-256. The build tools are version-pinned separately in [pyproject.toml](pyproject.toml).

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r dependencies.lock
python -m pip install --no-deps .
shape-replay smoke
```

The smoke run compiles eight modules and checks 11 call sequences in both directions of driver order. On the reference machine it printed

```text
PASS  352 pairs | 704 calls | 0 raw oracle mismatches | 0 raw driver differences | 0 injected | smoke.json
```

Use `--out fresh-name.json` to run again. Reports are never overwritten.

## See a failure on purpose

```bash
shape-replay control
```

**Expected exit code 1.** The positive control changes one element of a host copy **after** checking both raw results. It targets the third call of A → B → A, only for the transposed, dynamic VMVX path on `local-task`. The first cell changes from 117 to 118 in each pass. The unmodified IREE outputs agree.

```text
HOST-COPY POSITIVE CONTROL | raw checks precede any edit
MISMATCH  352 pairs | 704 calls | 0 raw oracle mismatches | 0 raw driver differences | 2 injected | control.json
value at [0, 0]: expected 117, got 118
local-task/pilot/transposed/vmvx/dynamic  ABA  shape_excursion_only
shape-replay replay --case pilot --seed 17 --host-control --trace ABA --out repro.json
```

Run the last line to reproduce the two edits. The reduced run checks A, B, AA, AB, BA and ABA. All shorter sequences passed. Without AAA and ACA, it reports the narrower evidence as `history_only`. Remove `--host-control` and choose a fresh output path to check the same sequence with unmodified outputs.

## Why the middle call matters

| Sequence | What stays fixed | Question |
|---|---|---|
| A | An isolated request | Does A pass in a fresh context? |
| AAA | Inputs and shape | Does repetition alone matter? |
| ACA | Shape and final call index | Does a different middle payload matter? |
| ABA | Same A, same middle bytes as ACA | Does changing the middle dimensions matter? |

Each driver receives the same compiled bytes and independent copies of the same input bytes. Both the ordinary and transposed right operand layouts run through dynamic and static entry points on LLVM CPU and VMVX. IREE already [reuses dynamic functions](https://github.com/iree-org/iree/blob/07c56e2c0c88bc93d6a7b182413cd7cb2501d98b/tests/e2e/matmul/generate_e2e_matmul_tests.py#L118-L157) and [checks a host reference](https://github.com/iree-org/iree/blob/07c56e2c0c88bc93d6a7b182413cd7cb2501d98b/tools/testing/e2e/iree-e2e-matmul-test.cc#L607-L670). The focus here is pairing histories with a byte-matched middle control and reducing observed discrepancies to shorter sequences.

## Repeat the recorded experiment

```bash
shape-replay full --seed 17 --out run17.json
shape-replay full --seed 2026 --out run2026.json
python -m unittest discover -s tests -v
```

| Unmodified run | Driver pairs | Calls | Output elements | Raw mismatches |
|---|---:|---:|---:|---:|
| [Seed 17](results/seed17.json) | 1,056 | 2,112 | 174,720 | 0 |
| [Seed 2026](results/seed2026.json) | 1,056 | 2,112 | 174,720 | 0 |
| **Total** | **2,112** | **4,224** | **349,440** | **0** |

These two runs found no IREE defect. The totals exclude the [smoke run](results/smoke.json), [positive control](results/control.json), [reduced control](results/reduced.json) and repeats. Reused inputs and repeated calls do not estimate a general failure rate. Calls are sequential, even on the task driver. No inference about concurrent safety, speed, GPU behavior or model correctness follows.

**Exit codes** — `0` complete agreement, `1` observed mismatch including the deliberate control, `2` invalid arguments or a handled execution error. Check `stage`, `run_kind`, `raw_mismatches` and `raw_differences` before interpreting `drivers.*.findings`. See the [protocol, prior work and report fields](PROTOCOL.md) for details.

[MIT](LICENSE) covers original code, tests and documentation. [Third-party terms](THIRD_PARTY.md) apply separately. ChatGPT/Codex assisted with implementation, tests and documentation.
