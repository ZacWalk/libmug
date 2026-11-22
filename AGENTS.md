# libmug — agent instructions

[README.md](README.md) says what libmug covers and how to build and use it.
[docs/design.md](docs/design.md) says how detection and recognition work, how
the networks are stored and what the kernels do; read its section for what you
are changing. The headers in `include/libmug/` own the exact contracts, and
every source file opens with a `// Purpose:` comment that owns its own rules.

## Non-negotiables

- **Standard C++20 and Highway only.** No OS header, no application type, no
  other library in the public API. Pixels arrive through an `image_view` the
  caller fills, so the library builds on Windows and Linux, for x64, x86 and
  ARM64.
- **Read pixels where they lie.** libmug never copies, converts or turns a whole
  picture: it reduces to the plane the detector reads row by row, turns only
  that small plane, and samples crops straight from the caller's memory. Every
  pixel format and orientation reads alike to rounding.
- **Held to the references.** The detector finds what libfacedetection's own
  finds, exactly on grey pictures; SFace's vector is OpenCV's to the quantized
  weights' rounding. A change that moves either must say why in
  docs/design.md and keep its test's bar. A change to how a vector is made -
  the detector's input, the template, the sampling, the weights or their
  storage - moves `pipeline_version` in `embed.cpp`, or the converter's hash
  moves the model id itself, so old vectors are never compared with new ones.
- **The weights are fetched, not vendored.** The pins are in
  `cmake/dd-dependencies.json`, and `tools/models.py` converts what they fetch
  as the build runs, with Python's standard library alone. Never commit weights
  or patch a fetched file; never quantize further without measuring LFW's
  verification pairs against single precision, as docs/design.md records.
- **One order of summation on every instruction set.** A kernel's output may
  differ between instruction sets by rounding alone, and every kernel is tested
  against a plain loop under every set the build dispatches to.
- **Never set the CRT.** `CMAKE_MSVC_RUNTIME_LIBRARY` is the consumer's choice.

## Layout

| Path | What it holds |
|---|---|
| `include/libmug/image.h`, `src/image.cpp` | Views, orientation and affine geometry, and the luminance the detector reads |
| `include/libmug/detect.h`, `src/detect.cpp` | YuNet: the network, its selection, and the stable order; and the template fit, which recognition crops by and a detection-only build keeps |
| `include/libmug/embed.h`, `src/embed.cpp` | The crop, SFace and the model id; left out when `LIBMUG_RECOGNITION` is off |
| `src/kernels.h`, `src/kernels.cpp` | Every SIMD kernel, written once over Highway and dispatched at run time |
| `src/network.h`, `src/blob.h`, `src/blob.cpp`, `src/memory.h` | Weights read from the blob into the kernels' layouts, and the aligned buffers a detector or embedder reuses |
| `tools/models.py` | The converter from the fetched networks to the blob |
| `cmake/` | The pins, Highway, the conversion, and what the tests alone build |
| `tests/` | `TEST("name")` blocks with `CHECK` macros; `pictures.h` decodes libfacedetection's sample photographs and makes the pictures the tests read |

## Verifying a change

Build and test as [README.md](README.md#building) shows. Run one test by name
with `build\x64-windows\debug\libmug_tests.exe "<part of the name>"`, and read
the test count, not just the exit code. A change is done when both
configurations pass on Windows, with no warning at MSVC's `/W4`, and GCC builds
both without warnings - on Linux or in WSL, `.\dd.ps1 test` builds with GCC. Lint
a change with clang-tidy and `.clang-tidy`.

| After changing | Also |
|---|---|
| A kernel | Benchmark it under each instruction set as well as testing it: MSVC compiles a vector constant a loop carries, or a vector a lambda captures, into a stall at every use (docs/design.md#the-kernels), and a kernel slower under AVX2 than under SSE2 is the sign. Build for x86, which dispatches to SSE2 alone |
| The converter or the blob | Check the converted networks over LFW against single precision before and after |
| Anything a vector depends on | Run Diffractor's face tests, whose records carry the model id |

Diffractor builds a sibling `../libmug` checkout in place of its pin when there
is one, so its tests exercise your working tree.

## Style

Tabs, snake_case, a `// Purpose:` comment at the top of every file, and comments
only where the code needs explaining. A new file carries
`SPDX-License-Identifier: MIT`.

The layout is `.clang-format`'s - tabs, Allman braces, 120 columns - applied by
`.\dd.ps1 fmt`, which needs clang-format on the PATH (Visual Studio installs one
in `VC\Tools\Llvm\x64\bin`; dd looks only on the PATH). `.clang-format-ignore`
keeps it off the vendored dd.
