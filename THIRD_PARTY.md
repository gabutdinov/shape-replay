# Scope and third-party software

The [MIT license](LICENSE) applies to original Shape Replay code, tests and documentation only. Third-party software, names and marks remain subject to their own terms. The input tensors are synthetic. Recorded measurements and digests describe these runs. No dependency wheels, compiled VM modules, upstream test files or logos are bundled. No affiliation with or endorsement by the projects mentioned here is implied.

- [IREE compiler](https://pypi.org/project/iree-base-compiler/3.15.0/), [runtime](https://pypi.org/project/iree-base-runtime/3.15.0/) and [core](https://pypi.org/project/iree-base-core/3.15.0/) wheels declare Apache-2.0. The [upstream source license](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/LICENSE) also describes the LLVM exceptions and logo restrictions.
- NumPy 2.2.6 uses [BSD-3-Clause](https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt). See its [bundled notices](https://github.com/numpy/numpy/blob/v2.2.6/LICENSES_bundled.txt) and the specific wheel's notices.
- Other pinned runtime dependencies are dacite and pluggy (MIT), ml-dtypes (Apache-2.0), mpmath and SymPy (BSD). See the license files in each separately installed distribution. Build and CI tools are also obtained separately.

The Linalg example expresses standard matrix multiplication using independently written MLIR templates. See [the protocol](PROTOCOL.md) for related work and pinned source references.
