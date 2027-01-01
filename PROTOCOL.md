# Shape Replay · protocol 2

The unit of comparison is a matched pair of synchronous host observations, one from each driver. The same operation is checked by three routes — an exact scalar oracle, the other driver and alternate compilation paths. This is a bounded correctness probe for one i32 Linalg matmul.

## Inputs

| Case | A and C, M × K × N | B, M × K × N | Left and right element counts |
|---|---|---|---|
| pilot | 6 × 17 × 3 | 34 × 3 × 17 | 102 and 51 |
| below8 | 8 × 7 × 8 | 7 × 8 × 7 | 56 and 56 |
| above8 | 8 × 9 × 8 | 9 × 8 × 9 | 72 and 72 |

[IREE’s small cases](https://github.com/iree-org/iree/blob/07c56e2c0c88bc93d6a7b182413cd7cb2501d98b/tests/e2e/matmul/generate_e2e_matmul_tests.py#L38-L51) motivate testing either side of eight. The actual tiles selected in these i32 runs are unknown. For each case reset PCG64 to the requested seed, draw A then B in [−7, 7], left then right. In both layouts the logical products of A and B stay the same. The physical right operand has shape K×N or N×K. Within each layout, C reshapes B's exact byte streams to A's dimensions. C is layout-specific. Each A uses fresh copies of the same bytes.

The generator zero-initializes an M×N result and reads N from RHS axis 1 for ordinary storage and axis 0 for transposed storage. The reference sums products using Python integers. K ≤ 17 bounds the absolute sum by 833. Exact output shape, int32 dtype and every element must match. The tests independently recompute the reference digests via int64 NumPy multiplication.

## Execution

1. Run A, B, C, AA, AB, AC, BA, CA, AAA, ABA and ACA, then reverse trace order. For each trace, start a fresh context per driver. Reuse that context within the trace. The dynamic entry point serves all three inputs. The static module has separate A and B entry points, with C using A's entry.
2. Check both registered driver names and [actual HAL device IDs](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/bindings/python/hal.cc#L1642-L1645). Compile each distinct MLIR and flag combination once per run. [Load the same bytes](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/bindings/python/iree/runtime/system_api.py#L257-L266) for both drivers. Each shape pair has two layouts × two backends × two modes. Dynamic modules are reused across shape pairs.
3. Invoke [local-sync](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/hal/drivers/local_sync/registration/driver_module.c#L17-L26) first in pass one, [local-task](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/hal/drivers/local_task/registration/driver_module.c#L23-L33) first in pass two. Read back and copy each result before the next call. The driver and trace orders change together. Devices and process state can persist. The task driver may schedule work internally. We did not measure overlap or worker counts. See [VM synchronization](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/vm/context.h#L32-L50).
4. Compare each output to the oracle and compare drivers directly. Compare dynamic with static and LLVM CPU with VMVX at matched trace, pass and call. Agreement between two incorrect paths cannot override an oracle failure.

One full seed has 3 cases × 8 paths × 2 passes × 22 calls across the 11 traces = 1,056 pairs. A return to A is compared with all first-call A observations, including fresh A, then with AAA and ACA. Matching middle bytes controls the input payload. Shape changes also affect work, output size and static dispatch. These tests cannot identify the cause of a discrepancy on their own.

## Reading the JSON

- Require `stage: complete` before comparing totals. `command`, `version`, `protocol`, `run_kind`, `seed`, dependency versions, driver order and source hash describe the run. `data` holds input and reference fingerprints. `modules` records flags, MLIR and VM bytecode hashes, pair counts and element coverage per driver.
- `raw_mismatches` counts calls failing the scalar oracle. `raw_differences` counts disagreeing driver pairs. `mismatches` and `observed_differences` include edits when `run_kind` is `host_copy_control`. The nested `drivers` records carry device IDs, counts, comparisons and findings.
- A discrepancy records the driver, layout, backend and mode scope, call position, first difference, pass, expected reference via the input label, failing tensor digest, MLIR and suggested replay command. Multiple failing paths can be wrong in different ways. A prefix includes occurrences inside longer traces.
- `fails_alone` and `also_fails_alone` identify isolated failures. `history_only` requires a clean isolated terminal input. `shape_excursion_only` additionally requires the full matched controls and shorter traces to pass for that path. `unstable` records inconsistent observations. The shortest observed stable witness preserves the final input and erroneous tensor among tested deletions. It does not shrink dimensions or guarantee reproduction of an intermittent failure.
- Treat a real discrepancy as a candidate. Preserve exact inputs, flags and logs, repeat independently and separate generation, compilation, loading and invocation before attributing it. Errors can produce a partial record. An invalid output path, import failure or process crash may leave no JSON.

## Reproducibility and prior work

The supplied records use CPython 3.12.16 on Linux x86-64, NumPy 2.2.6 and IREE wheels 3.15.0. The compiler banner reports 3.15.0rc20261212 at `d7527a5cff72bee3e268349bf6a2d6a28a01e428`. Exact JSON comparisons assume the same environment and release source. Bytecode or version fields can differ elsewhere. The tested commands are in [README.md](README.md).

IREE already [deduplicates generated dynamic functions](https://github.com/iree-org/iree/blob/07c56e2c0c88bc93d6a7b182413cd7cb2501d98b/tests/e2e/matmul/generate_e2e_matmul_tests.py#L118-L157), [executes tests in one context](https://github.com/iree-org/iree/blob/07c56e2c0c88bc93d6a7b182413cd7cb2501d98b/tools/testing/e2e/test_utils.c#L480-L507) and [checks a host reference](https://github.com/iree-org/iree/blob/07c56e2c0c88bc93d6a7b182413cd7cb2501d98b/tools/testing/e2e/iree-e2e-matmul-test.cc#L607-L670). These are source references at 07c56e2. The experiment runs released wheels. [OpenVINO](https://github.com/openvinotoolkit/openvino/blob/85a1c322e679bc37d3617248edca1c5472cbff80/src/plugins/intel_cpu/tests/functional/custom/single_layer_tests/instances/x64/matmul.cpp#L514-L522) includes a returning matmul shape. [CoralNPU check_gen](https://github.com/google-coral/coralnpu-compiler/blob/943887c83f3ef6aece0a1e7a1a54bc837f734664/tools/check_gen/README.md#L29-L41) computes expected constants by running the test function. [NNSmith](https://github.com/ise-uiuc/nnsmith/blob/bc0af42c7d5fc4fd201efb76e5313f6298c2d573/doc/cli.md#L47-L61) supports generated models, stored oracles and backend comparison. [MLIRSmith](https://github.com/Colloportus0/MLIRSmith/blob/16cb940f8dda7b8a8f242642c13c38f32339f327/README.md#L1-L3) and [SYNTHFUZZ](https://github.com/UCLA-SEAL/SynthFuzz/blob/3029343a0f972b6f949fd69cd3f6c0ee26dd8a67/README.md#L46-L65) explore generated or mutated programs. Shape Replay keeps the operation fixed and pairs controlled histories across two CPU drivers. No priority claim is made.
