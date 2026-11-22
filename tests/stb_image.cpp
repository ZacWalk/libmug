// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: stb_image's JPEG decoder, built on its own for the tests, which read libfacedetection's sample
// photographs with it.

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#include "stb_image.h"
