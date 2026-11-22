# libmug

[![CI](https://github.com/ZacWalk/libmug/actions/workflows/ci.yml/badge.svg)](https://github.com/ZacWalk/libmug/actions/workflows/ci.yml)

A C++20 library that finds the faces in a picture and makes each one a vector
two faces of one person share. It reads the pixels an application has already
decoded - packed blue, green and red, NV12, or one plane of luma - where they
lie, and runs two networks on its own SIMD kernels: YuNet, libfacedetection's
detector, and SFace, the OpenCV Zoo's recogniser. Both networks' weights are
compiled in, SFace's quantized to 6.9 MB.

libmug is the face layer of [Diffractor](https://github.com/ZacWalk/diffractor),
whose face search runs it over pictures [libfiles](https://github.com/ZacWalk/libfiles)
decodes, and of [low-ban](https://github.com/ZacWalk/low-ban), which finds
faces alone in each webcam frame.

## What it covers

| Area | Header |
|---|---|
| A view of pixels the caller owns, the orientation it is shown in, affine maps, and the luminance the detector reads | [image.h](include/libmug/image.h) |
| Faces: boxes, five landmarks and a confidence, upright, in a stable order; and the fit of the landmarks to SFace's template | [detect.h](include/libmug/detect.h) |
| The aligned crop SFace reads, its 128-value vector, and the model id two vectors are compared by | [embed.h](include/libmug/embed.h) |

[docs/design.md](docs/design.md) says how each step works, how the networks are
stored and what they cost.

## Building

The library builds with MSVC on Windows and GCC on Linux, for x64, x86 and
ARM64. The vendored [dd](https://github.com/ZacWalk/dd) builds and tests it for
x64:

```pwsh
.\dd.ps1 build            # Debug and Release
.\dd.ps1 test             # the libmug suite in both
```

Highway, libfacedetection's archive and SFace's ONNX file are fetched from
upstream at their pins in [cmake/dd-dependencies.json](cmake/dd-dependencies.json).
[tools/models.py](tools/models.py) converts both networks as the build runs, so
the build needs a Python 3 interpreter; it uses only the standard library.

| Option | Default | What it does |
|---|---|---|
| `LIBMUG_HIGHWAY_TARGET` | empty | A Highway target the consumer already builds, linked instead of fetching Highway, so an application has one copy |
| `LIBMUG_OPTIMIZE` | `ON` | Compiles libmug's own targets for speed in every configuration: optimised in Debug, where unoptimised SIMD code takes seconds a face, and never for size or with MSVC's `/GL`, which cost the kernels a tenth of their speed |
| `LIBMUG_RECOGNITION` | `ON` | Builds recognition: fetches and converts SFace and compiles the embedder. Off, libmug finds faces and fits them to the template, and SFace is never downloaded |
| `FETCHCONTENT_SOURCE_DIR_SFACE` | empty | A folder holding `face_recognition_sface_2021dec.onnx`, used instead of downloading it |

The CRT is the consumer's choice.

## Using it

```cmake
include(FetchContent)
set(LIBMUG_HIGHWAY_TARGET libfiles::highway)   # optional
FetchContent_Declare(libmug
    GIT_REPOSITORY https://github.com/ZacWalk/libmug.git
    GIT_TAG        <commit>)
FetchContent_MakeAvailable(libmug)
target_link_libraries(app PRIVATE libmug::libmug)
```

Setting `FETCHCONTENT_SOURCE_DIR_LIBMUG` to a local checkout builds it in place
of the pinned commit.

```cpp
#include "libmug/detect.h"
#include "libmug/embed.h"

libmug::image_view view;                      // pixels the application decoded
view.format = libmug::pixel_format::bgrx8;
view.width = width;
view.height = height;
view.pixels = pixels;
view.stride = stride;
view.orientation = libmug::orientation::right_top;   // as EXIF says the picture is shown

libmug::face_detector detector;               // one per thread, reused
libmug::face_embedder embedder;
const auto found = detector.detect(view);     // faces upright, in found.shown's pixels

for (const auto& face : found.faces)
{
    libmug::face_vector v;
    if (embedder.embed(view, face.marks, 0.25, v))
    {
        // v is normalised: the dot product of two vectors is their cosine. One person's faces score above
        // about 0.363, where SFace's authors place the threshold.
    }
}
```

Vectors are comparable only when they carry the same `libmug::model_id()`.

## Documentation

- [docs/design.md](docs/design.md) - detection, recognition, the stored
  networks, the kernels, and how each is held to its reference.
- [AGENTS.md](AGENTS.md) - rules for contributors and coding agents.

## Licence

MIT; see [LICENSE](LICENSE). The vendored dd build driver (`dd.ps1`, `.dd/`) is
MIT too.

A program that links libmug carries two networks' weights, and with them two
more licences, whose texts are in [licences](licences):

- YuNet's weights are libfacedetection's, Copyright (c) 2015-2019 Shiqi Yu,
  under the BSD 3-Clause licence:
  [licences/libfacedetection-BSD-3-Clause.txt](licences/libfacedetection-BSD-3-Clause.txt).
- SFace's weights are the OpenCV Zoo's, under the Apache License 2.0:
  [licences/Apache-2.0.txt](licences/Apache-2.0.txt).

Anyone distributing such a program must include both notices with it. Highway
is Apache-2.0 or BSD-3-Clause. The tests alone build libfacedetection's own
detector, to hold libmug's to it, and stb_image, which is public domain.
