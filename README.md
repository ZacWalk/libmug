# libmug

[![CI](https://github.com/ZacWalk/libmug/actions/workflows/ci.yml/badge.svg)](https://github.com/ZacWalk/libmug/actions/workflows/ci.yml)

A C++23 library that finds the faces in a picture and makes each a vector that
two faces of one person share. It reads pixels an application has already
decoded - packed blue, green and red, NV12, or one plane of luma - where they
lie, and runs two networks on its own SIMD kernels: YuNet, libfacedetection's
detector, and SFace, the OpenCV Zoo's recogniser. Both networks' weights are
compiled in, SFace's quantized to 6.9 MB.

It is the face layer of [Diffractor](https://github.com/ZacWalk/diffractor),
whose face search runs it over pictures [libfiles](https://github.com/ZacWalk/libfiles)
decodes, and of [low-ban](https://github.com/ZacWalk/low-ban), which finds
faces alone in each webcam frame.

## What it covers

| Header | What it gives |
|---|---|
| [image.h](include/libmug/image.h) | A view of pixels the caller owns - libfiles' `image_view`, member for member - its orientation, affine maps, and the luminance the detector reads |
| [detect.h](include/libmug/detect.h) | Faces - boxes, five landmarks and a confidence - upright and in a stable order; the landmarks' fit to SFace's template |
| [embed.h](include/libmug/embed.h) | SFace's aligned crop, its 128-value vector, and the model id vectors are compared by |
| [result.h](include/libmug/result.h) | `error`, `describe()` and `result<T>` |
| `version.h` | Generated: `LIBMUG_VERSION_*` and `LIBMUG_HAS_RECOGNITION` |

## Using it

```cmake
include(FetchContent)
# Optional: set LIBMUG_HIGHWAY_TARGET to link an existing Highway target;
# libfiles::highway is reused automatically when already defined in the build.
FetchContent_Declare(libmug
    GIT_REPOSITORY https://github.com/ZacWalk/libmug.git
    GIT_TAG        <commit>)
FetchContent_MakeAvailable(libmug)
target_link_libraries(app PRIVATE libmug::libmug)
```

```cpp
#include "libmug/detect.h"
#include "libmug/embed.h"

libmug::image_view view{pixels, stride, width, height, libmug::pixel_format::bgrx8};   // pixels already decoded
view.orientation = libmug::orientation::right_top;   // as EXIF says the picture is shown

libmug::face_detector detector;               // one per thread, reused
libmug::face_embedder embedder;
const auto found = detector.detect(view);     // a result: the faces upright, in found->shown's pixels

for (const auto& face : found->faces)         // none where detection failed - found.error() says why
{
    if (const auto v = embedder.embed(view, face.marks, 0.25))
    {
        // *v is normalised: the dot product of two vectors is their cosine. One person's faces score above
        // about 0.363, where SFace's authors place the threshold.
    }
}
```

Every call that can fail answers a `libmug::result<T>` - the value, or an
`error` saying why - and nothing throws but `std::bad_alloc`
([conventions](docs/design.md#the-apis-conventions)). Vectors compare only when
their `libmug::model_id()` matches. `FETCHCONTENT_SOURCE_DIR_LIBMUG` builds a
local checkout in place of the pin; the CRT is the consumer's choice.

## Building and testing

MSVC on Windows, GCC on Linux and Clang on macOS, for x64, x86 and ARM64. The
repo's `dd` wrappers (`.\dd.ps1` on Windows, `./dd` on Linux/macOS) drive CMake
and CTest through `CMakePresets.json`:

```pwsh
.\dd.ps1 build            # Debug and Release (./dd build on Linux/macOS)
.\dd.ps1 test             # the libmug suite in both
```

The build fetches Highway, libfacedetection's archive and SFace's ONNX file at
their pins in [cmake/dd-dependencies.json](cmake/dd-dependencies.json), and
[tools/models.py](tools/models.py) converts both networks, so it needs Python 3
(standard library only). `LIBMUG_RECOGNITION=OFF` builds detection alone and
never downloads SFace; [docs/design.md](docs/design.md#build-options) lists every
option.

## Documentation

- [docs/design.md](docs/design.md) - detection, recognition, the stored
  networks, the kernels, their cost, and how each is held to its reference.
- [AGENTS.md](AGENTS.md) - rules for contributors and coding agents.

## Licence

MIT; see [LICENSE](LICENSE).

A program that links libmug carries both networks' weights and their licences,
whose texts are in [licences](licences); anyone distributing it must include
both notices:

- YuNet's weights are libfacedetection's, Copyright (c) 2015-2019 Shiqi Yu,
  BSD 3-Clause: [licences/libfacedetection-BSD-3-Clause.txt](licences/libfacedetection-BSD-3-Clause.txt).
- SFace's weights are the OpenCV Zoo's, Apache License 2.0:
  [licences/Apache-2.0.txt](licences/Apache-2.0.txt).

Highway is Apache-2.0 or BSD-3-Clause. libfacedetection's own detector, which
libmug's is held to, and stb_image, which is public domain, are built for the
tests alone.
