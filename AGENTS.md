# libmug — agent instructions

[README.md](README.md): what libmug covers, how to build and use it.
[docs/design.md](docs/design.md): how detection, recognition, the stored
networks and the kernels work - read the section for what you change. The
headers in `include/libmug/` own the exact contracts; each source file's opening
`// Purpose:` comment owns its own rules.

## Non-negotiables

- **Standard C++23 and Highway only.** No OS header, application type or other
  library in the public API. Pixels arrive through an `image_view` the caller
  fills, so it builds on Windows and Linux, for x64, x86 and ARM64.
- **Read pixels where they lie.** Never copy, convert or turn a whole picture:
  reduce to the plane the detector reads row by row, turn only that small plane,
  and sample crops straight from the caller's memory. Every pixel format and
  orientation reads alike to rounding.
- **One view and one convention, shared with libfiles and libdesktop.**
  `image_view` has libfiles' members, order and names (format and orientation
  are libmug's own types, numbered alike); `pixel_format` has libfiles' numbers
  for the formats both read. libdesktop's `core::surface_view` shares those
  layout fields plus a planar colour description; its view adapter refuses a
  non-BT.601 matrix. Change shared fields in all three libraries together.
- **Failure says why.** Every fallible call answers a `result<T>`; nothing
  throws but `std::bad_alloc`.
- **Held to the references.** The detector finds what libfacedetection's own
  finds, exactly on grey pictures; SFace's vector is OpenCV's to the quantized
  weights' rounding. A change that moves either says why in docs/design.md and
  keeps its test's bar. A change to how a vector is made - detector input,
  template, sampling, weights or their storage - moves `pipeline_version` in
  `embed.cpp` (or the converter's hash moves the model id itself), so old and
  new vectors are never compared.
- **Weights are fetched, not vendored.** Pins are in
  `cmake/dd-dependencies.json`; `tools/models.py` converts the downloads during
  the build with Python's standard library alone. Never commit weights or patch
  a fetched file; never quantize further without measuring LFW's verification
  pairs against single precision, as docs/design.md records.
- **One order of summation on every instruction set.** Kernel outputs may differ
  between instruction sets by rounding alone; every kernel is tested against a
  plain loop under every set the build dispatches to.
- **Never set the CRT.** `CMAKE_MSVC_RUNTIME_LIBRARY` is the consumer's choice.

## Layout

| Path | Holds |
|---|---|
| `include/libmug/image.h`, `src/image.cpp` | Views, orientation, affine geometry, the luminance the detector reads |
| `include/libmug/result.h`, `src/result.cpp` | `error`, `describe()` and `result<T>` |
| `cmake/version.h.in` | `libmug/version.h`, generated into the build tree from `project()`'s version and `LIBMUG_RECOGNITION` |
| `include/libmug/detect.h`, `src/detect.cpp` | YuNet - network, selection, stable order - and the template fit, which recognition crops by and a detection-only build keeps |
| `include/libmug/embed.h`, `src/embed.cpp` | The crop, SFace and the model id; omitted when `LIBMUG_RECOGNITION` is off |
| `src/kernels.h`, `src/kernels.cpp` | Every SIMD kernel, written once over Highway, dispatched at run time |
| `src/network.h`, `src/blob.h`, `src/blob.cpp`, `src/memory.h` | Weights read from the blob into the kernels' layouts; the aligned buffers a detector or embedder reuses |
| `tools/models.py` | Converter from the fetched networks to the blob |
| `cmake/` | Pins, Highway, the conversion, test-only builds |
| `tests/` | `TEST("name")` blocks with `CHECK` macros; `pictures.h` decodes libfacedetection's sample photographs and makes the test pictures |

## Verifying a change

Build and test as [README.md](README.md#building-and-testing) shows. Run one
test with `build\x64-windows\debug\libmug_tests.exe "<part of the name>"`; read
the test count, not just the exit code. Done means both configurations pass on
Windows with no warning at MSVC's `/W4`, and GCC builds both warning-free (on
Linux or WSL, `.\dd.ps1 test` uses GCC). Lint with clang-tidy and `.clang-tidy`.

| After changing | Also |
|---|---|
| A kernel | Benchmark it under each instruction set, not just test it: MSVC compiles a vector constant a loop carries, or a vector a lambda captures, into a stall at every use (docs/design.md#the-kernels); a kernel slower under AVX2 than SSE2 is the sign. Build for x86, which dispatches to SSE2 alone |
| The converter or the blob | Check the converted networks over LFW against single precision, before and after |
| Anything a vector depends on | Run Diffractor's face tests, whose records carry the model id |

Diffractor builds a sibling `../libmug` checkout, when present, instead of its
pin, so its tests exercise your working tree.

## Style

Tabs, snake_case, a `// Purpose:` comment atop every file, comments only where
code needs explaining. New files carry `SPDX-License-Identifier: MIT`.

`.\dd.ps1 fmt` applies `.clang-format` (tabs, Allman braces, 120 columns); it
needs clang-format on the PATH - Visual Studio ships one in
`VC\Tools\Llvm\x64\bin`, but dd looks only on the PATH. `.clang-format-ignore`
keeps it off the vendored dd.
